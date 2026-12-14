#!/usr/bin/env bun
/**
 * CPU-only SM103a static compiler resource & SASS audit for crates/ds-cuda/csrc.
 *
 * Performs ZERO GPU allocations, kernel launches, or profiling.
 * Mirrors the exact nvcc flags in crates/ds-cuda/build.rs and compares:
 *   1. baseline (exact build.rs flags)
 *   2. verbose  (+ -Xptxas=-v)
 *   3. lineinfo (+ -Xptxas=-v -lineinfo, when --compare-lineinfo is enabled)
 *
 * Usage:
 *   bun scripts/sm103_static_audit.ts --out-dir <new-dir> [--work-dir <tmp>] [--no-lineinfo]
 */

import { createHash } from "crypto";
import { spawn, spawnSync } from "child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const CUDA_BIN = "/usr/local/cuda/bin";
const NVCC = join(CUDA_BIN, "nvcc");
const CUOBJDUMP = join(CUDA_BIN, "cuobjdump");
const CUDA_INC = "/usr/local/cuda/include";

// Must stay aligned with crates/ds-cuda/build.rs
const CU_STEMS = [
  "ds_norm_rope",
  "ds_quant_gemm",
  "ds_attention",
  "ds_moe",
  "ds_cublaslt",
  "ds_megakernel",
  "ds_vision",
] as const;

const COMMON_HEADERS = [
  "crates/ds-cuda/csrc/ds_kernels.h",
  "crates/ds-cuda/csrc/ds_common.cuh",
  "crates/ds-cuda/csrc/ds_pdl.cuh",
] as const;

const BUILD_RS_NVCC_FLAGS = [
  "-gencode=arch=compute_103a,code=sm_103a",
  "-O3",
  "--use_fast_math",
  "-std=c++20",
  "-Xcompiler",
  "-fPIC,-O3,-mcpu=neoverse-v2",
  "-I",
  "crates/ds-cuda/csrc",
  "-I",
  CUDA_INC,
];

interface PtxasKernel {
  name: string;
  arch: string;
  regs: number;
  barriers: number;
  smemBytes: number;
  cumulativeStackBytes: number;
  stackFrameBytes: number;
  spillStoreBytes: number;
  spillLoadBytes: number;
  cmem: string;
}

interface SassStats {
  name: string;
  insts: number;
  encodedWords: number;
  ldl: number;
  stl: number;
  ldg: number;
  stg: number;
  lds: number;
  lds128: number;
  ldsm: number;
  ldtm: number;
  sts: number;
  bar: number;
  shfl: number;
  mufu: number;
  mma: number;
  tcgen05: number;
  ldgsts: number;
  tma: number;
  f2fpE2m1: number;
  hfma2: number;
  shf: number;
  lop3: number;
  prmt: number;
  bra: number;
  sassSha256: string;
}

function sha256File(p: string): string {
  return createHash("sha256").update(readFileSync(p)).digest("hex");
}

function sha256Text(s: string): string {
  return createHash("sha256").update(s).digest("hex");
}

function runCmdSync(bin: string, args: string[]): string {
  const res = spawnSync(bin, args, { encoding: "utf8" });
  if (res.status !== 0) {
    throw new Error(`${bin} ${args.join(" ")} failed (exit ${res.status}): ${res.stderr}`);
  }
  return (res.stdout || "").trim();
}

function runAsync(bin: string, args: string[]): Promise<{ stdout: string; stderr: string; code: number }> {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => resolvePromise({ stdout, stderr, code: code ?? 1 }));
  });
}

function parsePtxasLog(txt: string): PtxasKernel[] {
  const kernels: PtxasKernel[] = [];
  let cur: PtxasKernel | null = null;
  for (const line of txt.split("\n")) {
    let m = line.match(/Compiling entry function '([^']+)' for '([^']+)'/);
    if (m) {
      cur = {
        name: m[1],
        arch: m[2],
        regs: 0,
        barriers: 0,
        smemBytes: 0,
        cumulativeStackBytes: 0,
        stackFrameBytes: 0,
        spillStoreBytes: 0,
        spillLoadBytes: 0,
        cmem: "",
      };
      kernels.push(cur);
      continue;
    }
    if (!cur) continue;
    m = line.match(/(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads/);
    if (m) {
      cur.stackFrameBytes = Number(m[1]);
      cur.spillStoreBytes = Number(m[2]);
      cur.spillLoadBytes = Number(m[3]);
    }
    if (line.includes("Used ") && line.includes("registers")) {
      const regM = line.match(/Used (\d+) registers/);
      if (regM) cur.regs = Number(regM[1]);
      const barM = line.match(/used (\d+) barriers/);
      if (barM) cur.barriers = Number(barM[1]);
      const cumM = line.match(/(\d+) bytes cumulative stack size/);
      if (cumM) cur.cumulativeStackBytes = Number(cumM[1]);
      const smemM = line.match(/(\d+) bytes smem/);
      if (smemM) cur.smemBytes = Number(smemM[1]);
      const cmemParts = [...line.matchAll(/(\d+ bytes cmem\[\d+\])/g)].map((x) => x[1]);
      if (cmemParts.length > 0) cur.cmem = cmemParts.join(", ");
    }
  }
  return kernels;
}

function parseSass(txt: string): Record<string, SassStats> {
  const funcs: Record<string, SassStats> = {};
  let cur: SassStats | null = null;
  let curEncodedWords: string[] = [];
  let expectHighWord = false;

  const finalize = () => {
    if (cur) {
      if (expectHighWord || cur.insts === 0 || curEncodedWords.length !== cur.insts * 2) {
        throw new Error(
          `Incomplete SASS parse for ${cur.name}: insts=${cur.insts}, encodedWords=${curEncodedWords.length}, expectHighWord=${expectHighWord}`,
        );
      }
      cur.encodedWords = curEncodedWords.length;
      cur.sassSha256 = sha256Text(curEncodedWords.join("\n"));
    }
  };

  for (const line of txt.split("\n")) {
    const fm = line.match(/Function\s*:\s*(\S+)/);
    if (fm) {
      finalize();
      cur = {
        name: fm[1],
        insts: 0,
        encodedWords: 0,
        ldl: 0,
        stl: 0,
        ldg: 0,
        stg: 0,
        lds: 0,
        lds128: 0,
        ldsm: 0,
        ldtm: 0,
        sts: 0,
        bar: 0,
        shfl: 0,
        mufu: 0,
        mma: 0,
        tcgen05: 0,
        ldgsts: 0,
        tma: 0,
        f2fpE2m1: 0,
        hfma2: 0,
        shf: 0,
        lop3: 0,
        prmt: 0,
        bra: 0,
        sassSha256: "",
      };
      curEncodedWords = [];
      expectHighWord = false;
      funcs[fm[1]] = cur;
      continue;
    }
    if (!cur) continue;
    // Instruction line: /*addr*/ OP ... ; /* 0x... */
    if (/^\s*\/\*[0-9a-f]+\*\//.test(line)) {
      const im = line.match(/^\s*\/\*[0-9a-f]+\*\/\s+(.*?)\s*;\s*\/\*\s*(0x[0-9a-fA-F]{16})\s*\*\/\s*$/);
      if (!im) {
        throw new Error(`Malformed SASS instruction line in ${cur.name}: ${line.trim()}`);
      }
      if (expectHighWord) {
        throw new Error(`Malformed SASS in ${cur.name}: encountered instruction before high control word`);
      }
      const raw = im[1].trim();
      curEncodedWords.push(im[2].toLowerCase());
      expectHighWord = true;
      const op = raw.replace(/^@!?U?P(\d+|T)\s+/, "").trim();
      cur.insts++;
      if (/^LDL(\b|\.)/.test(op)) cur.ldl++;
      else if (/^STL(\b|\.)/.test(op)) cur.stl++;
      else if (/^LDGSTS(\b|\.)/.test(op)) cur.ldgsts++;
      else if (/^LDGDEPBAR(\b|\.)/.test(op)) cur.bar++;
      else if (/^LDG(\b|\.)/.test(op)) cur.ldg++;
      else if (/^STG(\b|\.)/.test(op)) cur.stg++;
      else if (/^LDSM(\b|\.)/.test(op)) cur.ldsm++;
      else if (/^(LDTM|STTM)(\b|\.)/.test(op)) {
        cur.ldtm++;
        cur.tcgen05++;
      } else if (/^LDS\.128\b/.test(op)) cur.lds128++;
      else if (/^LDS(\b|\.)/.test(op)) cur.lds++;
      else if (/^STS(\b|\.)/.test(op)) cur.sts++;
      else if (/^(BAR|BSYNC|MEMBAR|FENCE|SYNCS|WARPSYNC|DEPBAR|UTCBAR)(\b|\.)/.test(op)) {
        cur.bar++;
        if (/^UTCBAR(\b|\.)/.test(op)) cur.tcgen05++;
      } else if (/^SHFL(\b|\.)/.test(op)) cur.shfl++;
      else if (/^MUFU(\b|\.)/.test(op)) cur.mufu++;
      else if (/^(HMMA|IMMA|QMMA|OMMA|DMMA|BMMA)(\b|\.)/.test(op)) cur.mma++;
      else if (/^(UTCMMA|UTCQMMA|UTCHMMA|UTCOMMA|TCGEN)(\b|\.)/.test(op)) {
        cur.mma++;
        cur.tcgen05++;
      } else if (/^(UTCCP|UTCATOMSWS|UTCSHIFT)(\b|\.)/.test(op)) cur.tcgen05++;
      else if (/^(UTMA[A-Z0-9]*|TMA[A-Z0-9]*)(\b|\.)/.test(op)) cur.tma++;
      else if (/^F2FP\.F16\.E2M1/.test(op)) cur.f2fpE2m1++;
      else if (/^HFMA2(\b|\.)/.test(op)) cur.hfma2++;
      else if (/^SHF\./.test(op)) cur.shf++;
      else if (/^LOP3(\b|\.)/.test(op)) cur.lop3++;
      else if (/^PRMT(\b|\.)/.test(op)) cur.prmt++;
      else if (/^BRA(\b|\.)/.test(op)) cur.bra++;
      continue;
    }
    // Continuation line with high 64-bit scheduling/control word: /* 0x... */
    if (/^\s*\/\*\s*0x/.test(line)) {
      const cm = line.match(/^\s*\/\*\s*(0x[0-9a-fA-F]{16})\s*\*\/\s*$/);
      if (!cm) {
        throw new Error(`Malformed SASS control word in ${cur.name}: ${line.trim()}`);
      }
      if (!expectHighWord) {
        throw new Error(`Malformed SASS in ${cur.name}: unexpected high control word without preceding instruction`);
      }
      curEncodedWords.push(cm[1].toLowerCase());
      expectHighWord = false;
    }
  }
  finalize();
  return funcs;
}

function parseArgs(argv: string[]) {
  let outDir = "";
  let workDir = "target/sm103-audit-work";
  let compareLineinfo = true;
  let maxSpillingKernels: number | null = null;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--out-dir") outDir = argv[++i] ?? "";
    else if (a === "--work-dir") workDir = argv[++i] ?? workDir;
    else if (a === "--no-lineinfo") compareLineinfo = false;
    else if (a === "--max-spilling-kernels") {
      const raw = argv[++i] ?? "";
      const parsed = Number(raw);
      if (!Number.isInteger(parsed) || parsed < 0) {
        throw new Error(`Invalid --max-spilling-kernels value: ${raw}`);
      }
      maxSpillingKernels = parsed;
    } else throw new Error(`Unknown argument: ${a}`);
  }
  if (!outDir) {
    throw new Error("Missing required --out-dir <path>");
  }
  return { outDir: resolve(outDir), workDir: resolve(workDir), compareLineinfo, maxSpillingKernels };
}

async function main() {
  const { outDir, workDir, compareLineinfo, maxSpillingKernels } = parseArgs(process.argv.slice(2));

  // Capture git provenance and compiler/source metadata BEFORE creating any output files
  const gitSha = runCmdSync("git", ["rev-parse", "HEAD"]);
  const gitStatus = runCmdSync("git", ["status", "--porcelain"]);
  const gitDirty = gitStatus.length > 0;
  const gitDiffDsCuda = gitDirty ? runCmdSync("git", ["diff", "HEAD", "--", "crates/ds-cuda/"]) : "";

  const compilerVersions = {
    nvcc: runCmdSync(NVCC, ["--version"]),
    ptxas: runCmdSync(join(CUDA_BIN, "ptxas"), ["--version"]),
    cuobjdump: runCmdSync(CUOBJDUMP, ["--version"]),
    nvdisasm: runCmdSync(join(CUDA_BIN, "nvdisasm"), ["--version"]),
  };

  const sourceHashes: Record<string, string> = {};
  for (const h of COMMON_HEADERS) sourceHashes[h] = sha256File(h);
  for (const stem of CU_STEMS) {
    const p = `crates/ds-cuda/csrc/${stem}.cu`;
    sourceHashes[p] = sha256File(p);
  }
  sourceHashes["crates/ds-cuda/build.rs"] = sha256File("crates/ds-cuda/build.rs");

  // Strict atomic no-clobber: refuse existing non-empty outDir and claim raw/ non-recursively
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`Refusing to clobber existing non-empty --out-dir: ${outDir}`);
  }
  mkdirSync(outDir, { recursive: true });
  try {
    mkdirSync(join(outDir, "raw"));
  } catch (err) {
    throw new Error(`Refusing to clobber --out-dir (failed to exclusively create raw/): ${String(err)}`);
  }

  writeFileSync(
    join(outDir, "raw", "compiler_versions.txt"),
    Object.entries(compilerVersions)
      .map(([k, v]) => `=== ${k} ===\n${v}\n`)
      .join("\n"),
  );
  if (gitDirty) {
    writeFileSync(join(outDir, "raw", "git_diff_ds_cuda.patch"), gitDiffDsCuda + (gitDiffDsCuda ? "\n" : ""));
  }

  mkdirSync(workDir, { recursive: true });
  const runWorkDir = mkdtempSync(join(workDir, "run-"));
  const baseDir = join(runWorkDir, "baseline");
  const verbDir = join(runWorkDir, "verbose");
  const liDir = join(runWorkDir, "lineinfo");

  const objectHashes: Record<string, { baselineObj: string; verboseObj: string; lineinfoObj?: string }> = {};
  const kernels: Array<
    PtxasKernel &
      SassStats & {
        tu: string;
        verboseSassSha256: string;
        verboseSassMatch: boolean;
        lineinfoSassSha256?: string;
        lineinfoSassMatch?: boolean;
      }
  > = [];
  const verboseDiffs: string[] = [];
  const lineinfoDiffs: string[] = [];
  const warnings: Record<string, string> = {};

  try {
    mkdirSync(baseDir, { recursive: true });
    mkdirSync(verbDir, { recursive: true });
    if (compareLineinfo) mkdirSync(liDir, { recursive: true });

    // Compile all 6 TUs in parallel (CPU-only); always settle all child processes before throwing
    const compileTasks: Promise<void>[] = [];
    for (const stem of CU_STEMS) {
      const src = `crates/ds-cuda/csrc/${stem}.cu`;
      compileTasks.push(
        runAsync(NVCC, ["-c", src, "-o", join(baseDir, `${stem}.o`), ...BUILD_RS_NVCC_FLAGS]).then((r) => {
          if (r.code !== 0) throw new Error(`nvcc baseline failed for ${stem}:\n${r.stderr}`);
          if (r.stderr.trim()) warnings[stem] = r.stderr.trim();
        }),
      );
      compileTasks.push(
        runAsync(NVCC, ["-c", src, "-o", join(verbDir, `${stem}.o`), ...BUILD_RS_NVCC_FLAGS, "-Xptxas=-v"]).then(
          (r) => {
            if (r.code !== 0) throw new Error(`nvcc -Xptxas=-v failed for ${stem}:\n${r.stderr}`);
            writeFileSync(join(outDir, "raw", `${stem}.ptxas.log`), r.stderr);
          },
        ),
      );
      if (compareLineinfo) {
        compileTasks.push(
          runAsync(NVCC, [
            "-c",
            src,
            "-o",
            join(liDir, `${stem}.o`),
            ...BUILD_RS_NVCC_FLAGS,
            "-Xptxas=-v",
            "-lineinfo",
          ]).then((r) => {
            if (r.code !== 0) throw new Error(`nvcc -lineinfo failed for ${stem}:\n${r.stderr}`);
            writeFileSync(join(outDir, "raw", `${stem}.lineinfo.ptxas.log`), r.stderr);
          }),
        );
      }
    }
    const settled = await Promise.allSettled(compileTasks);
    const rejected = settled.filter((s): s is PromiseRejectedResult => s.status === "rejected");
    if (rejected.length > 0) {
      throw rejected[0].reason;
    }

    // Extract cuobjdump resource usage and full encoded SASS in parallel per TU
    for (const stem of CU_STEMS) {
      const bObj = join(baseDir, `${stem}.o`);
      const vObj = join(verbDir, `${stem}.o`);
      const liObj = join(liDir, `${stem}.o`);

      objectHashes[stem] = {
        baselineObj: sha256File(bObj),
        verboseObj: sha256File(vObj),
        ...(compareLineinfo ? { lineinfoObj: sha256File(liObj) } : {}),
      };

      const [resOut, bSassOut, vSassOut, liSassOut] = await Promise.all([
        runAsync(CUOBJDUMP, ["--dump-resource-usage", bObj]),
        runAsync(CUOBJDUMP, ["-sass", bObj]),
        runAsync(CUOBJDUMP, ["-sass", vObj]),
        compareLineinfo ? runAsync(CUOBJDUMP, ["-sass", liObj]) : Promise.resolve({ stdout: "", stderr: "", code: 0 }),
      ]);
      if (resOut.code !== 0 || bSassOut.code !== 0 || vSassOut.code !== 0 || liSassOut.code !== 0) {
        throw new Error(`cuobjdump failed for ${stem}`);
      }
      writeFileSync(join(outDir, "raw", `${stem}.res.txt`), resOut.stdout);

      const ptxKernels = parsePtxasLog(readFileSync(join(outDir, "raw", `${stem}.ptxas.log`), "utf8"));
      const bSass = parseSass(bSassOut.stdout);
      const vSass = parseSass(vSassOut.stdout);
      const liSass = compareLineinfo ? parseSass(liSassOut.stdout) : {};

      for (const pk of ptxKernels) {
        const bs = bSass[pk.name];
        const vs = vSass[pk.name];
        const ls = compareLineinfo ? liSass[pk.name] : undefined;
        if (!bs || !vs) {
          throw new Error(`Missing SASS for ${pk.name} in ${stem}`);
        }
        const verboseSassMatch = bs.sassSha256 === vs.sassSha256;
        if (!verboseSassMatch) verboseDiffs.push(`${stem}:${pk.name}`);

        let lineinfoSassMatch: boolean | undefined;
        if (compareLineinfo) {
          lineinfoSassMatch = Boolean(ls && bs.sassSha256 === ls.sassSha256);
          if (!lineinfoSassMatch) lineinfoDiffs.push(`${stem}:${pk.name}`);
        }

        kernels.push({
          tu: stem,
          ...pk,
          ...bs,
          verboseSassSha256: vs.sassSha256,
          verboseSassMatch,
          ...(compareLineinfo ? { lineinfoSassSha256: ls?.sassSha256, lineinfoSassMatch } : {}),
        });
      }
    }
  } finally {
    rmSync(runWorkDir, { recursive: true, force: true });
  }

  kernels.sort(
    (a, b) =>
      b.spillStoreBytes + b.spillLoadBytes - (a.spillStoreBytes + a.spillLoadBytes) ||
      b.stackFrameBytes - a.stackFrameBytes ||
      b.regs - a.regs ||
      b.insts - a.insts,
  );

  const report = {
    schema_version: 1,
    generated_at_iso: new Date().toISOString(),
    gpu_execution: "NONE (CPU-only nvcc + cuobjdump static audit)",
    caveats: [
      "Static local-memory stack frame allocation is not dynamic local-memory traffic.",
      "Register counts and zero static spills do not prove stall-free execution on hardware.",
      "Object (.o) SHA-256 hashes include host ELF metadata/timestamps; GPU codegen identity is verified via full 128-bit encoded per-kernel SASS SHA-256 (opcode + scheduling/control words).",
    ],
    revision: { git_sha: gitSha, git_dirty: gitDirty },
    nvcc_flags: BUILD_RS_NVCC_FLAGS,
    source_sha256: sourceHashes,
    object_sha256: objectHashes,
    compiler_warnings: warnings,
    summary: {
      total_tus: CU_STEMS.length,
      total_kernels: kernels.length,
      kernels_with_spills: kernels.filter((k) => k.spillStoreBytes > 0 || k.spillLoadBytes > 0).length,
      kernels_with_stack_frame: kernels.filter((k) => k.stackFrameBytes > 0).length,
      verbose_sass_diffs: verboseDiffs.length,
      lineinfo_sass_diffs: compareLineinfo ? lineinfoDiffs.length : null,
    },
    kernels,
  };

  writeFileSync(join(outDir, "report.json"), JSON.stringify(report, null, 2) + "\n");

  const mdLines: string[] = [
    "# SM103a Static Kernel Resource & SASS Audit",
    "",
    `- **Generated**: \`${report.generated_at_iso}\``,
    `- **Git SHA**: \`${gitSha}\` (dirty=\`${gitDirty}\`)`,
    `- **GPU Execution**: \`NONE\` (CPU-only \`nvcc\` + \`cuobjdump\` static audit)`,
    `- **Kernels Audited**: \`${kernels.length}\` across \`${CU_STEMS.length}\` TUs (\`sm_103a\`)`,
    `- **Baseline vs \`-Xptxas=-v\` SASS diffs**: \`${verboseDiffs.length} / ${kernels.length}\``,
    `- **Baseline vs \`-lineinfo\` SASS diffs**: \`${compareLineinfo ? `${lineinfoDiffs.length} / ${kernels.length}` : "not run"}\``,
    `- **Kernels with static register spills**: \`${report.summary.kernels_with_spills}\``,
    `- **Kernels with static local stack frame**: \`${report.summary.kernels_with_stack_frame}\``,
    "",
    "## Caveats",
    ...report.caveats.map((c) => `- ${c}`),
    "",
    "## Top Kernels (by spill, stack, registers, SASS insts)",
    "",
    "| TU | Regs | Stack B | Spill S/L B | Smem B | Insts | LDL/STL | LDS/LDS128/LDSM | BAR | MMA/TC5/TMEM | LDGSTS/TMA | F2FP.E2M1 | SHF/LOP3/PRMT | Kernel |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const k of kernels.slice(0, 35)) {
    mdLines.push(
      `| \`${k.tu}\` | ${k.regs} | ${k.stackFrameBytes} | ${k.spillStoreBytes}/${k.spillLoadBytes} | ${k.smemBytes} | ${k.insts} | ${k.ldl}/${k.stl} | ${k.lds}/${k.lds128}/${k.ldsm} | ${k.bar} | ${k.mma}/${k.tcgen05}/${k.ldtm} | ${k.ldgsts}/${k.tma} | ${k.f2fpE2m1} | ${k.shf}/${k.lop3}/${k.prmt} | \`${k.name}\` |`,
    );
  }
  mdLines.push("");
  writeFileSync(join(outDir, "report.md"), mdLines.join("\n"));

  console.log(
    `SM103a static audit complete: ${kernels.length} kernels, ${report.summary.kernels_with_spills} with spills, ` +
      `${report.summary.kernels_with_stack_frame} with stack frame, ` +
      `lineinfo SASS diffs=${compareLineinfo ? lineinfoDiffs.length : "skipped"}. Output: ${outDir}`,
  );

  if (maxSpillingKernels !== null && report.summary.kernels_with_spills > maxSpillingKernels) {
    console.error(
      `FAIL: ${report.summary.kernels_with_spills} kernels have static register spills (limit=${maxSpillingKernels}).`,
    );
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
