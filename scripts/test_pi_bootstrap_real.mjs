// Disposable real-package smoke test. Run through run_test_cycle.sh --command.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
const repo = resolve(import.meta.dirname, '..');
const temp = mkdtempSync(join(tmpdir(),'pi-bootstrap-real-'));
const home = join(temp,'home'); mkdirSync(home);
const quote = s => `'${s.replaceAll("'", "'\\''")}'`;
// A fresh-machine environment, without this host's provider API credentials.
const env = {PATH:process.env.PATH,LANG:'C.UTF-8',TERM:'xterm-256color',HOME:home,MISE_DATA_DIR:join(temp,'mise-data'),MISE_CONFIG_DIR:join(temp,'mise-config'),MISE_CACHE_DIR:join(temp,'mise-cache'),MISE_YES:'1',ZDOTDIR:join(home,'zsh'),XDG_CONFIG_HOME:join(home,'config')};
try {
  const models = {providers:{'ds-local':{api:'openai-responses',baseUrl:'http://127.0.0.1:9/v1',apiKey:'ds-local',models:[{id:'current',name:'DeepSeek test config',reasoning:true,input:['text'],contextWindow:8192,maxTokens:4096}]}}};
  const defaults = {defaultProvider:'ds-local',defaultModel:'current',enabledModels:['ds-local/current']};
  const installer = join(temp,'pi.sh');
  writeFileSync(installer,readFileSync(join(repo,'crates/ds-server/web/pi.sh'),'utf8')
    .replaceAll('@@BUN_VERSION@@','1.4.5')
    .replace('@@MODELS_JSON@@',JSON.stringify(models,null,2)).replace('@@SETTINGS_JSON@@',JSON.stringify(defaults,null,2)));
  const run = (command,args,timeout=90000) => {
    const result = spawnSync(command,args,{env,cwd:temp,encoding:'utf8',timeout});
    process.stdout.write(result.stdout || ''); process.stderr.write(result.stderr || '');
    assert.equal(result.status,0,`${command}: ${result.error || result.stderr}`);
    return result.stdout;
  };
  // Seed a stale install with a lockfile: rerunning the installer must upgrade it.
  const runtime = join(home,'.pi-local/runtime'); mkdirSync(runtime,{recursive:true});
  writeFileSync(join(runtime,'package.json'),JSON.stringify({private:true,dependencies:{'@earendil-works/pi-coding-agent':'1.6.1'}}));
  run('mise',['exec','bun@1.4.5','--','bun','install','--ignore-scripts','--cwd',runtime]);
  run('/bin/bash',[installer]);
  const launcher = join(home,'.local/bin/pi-local');
  const catalog = run(launcher,['--list-models']);
  assert(catalog.includes('ds-local') && catalog.includes('current'));
  assert(!catalog.includes('anthropic') && !catalog.includes('huggingface'), 'Fresh isolated install should have only server models available');
  // The real one-liner runs on a PTY with its stdin still connected to a pipe.
  // --version makes this bounded and non-generative while exercising tty handoff.
  const output = run('/usr/bin/script',['-q','-e','-c',`${quote('/bin/bash')} ${quote(installer)} --version < /dev/null`,'/dev/null']);
  assert(!output.includes('No interactive terminal;'), 'Installer must reconnect to /dev/tty');
  const installed = JSON.parse(readFileSync(join(home,'.pi-local/runtime/node_modules/@earendil-works/pi-coding-agent/package.json'),'utf8')).version;
  const latest = (await (await fetch('https://registry.npmjs.org/@earendil-works/pi-coding-agent/latest')).json()).version;
  assert.equal(installed,latest,'Installer must install the current npm release, not a pinned one');
  assert(output.includes(installed));
  assert.deepEqual(JSON.parse(readFileSync(join(home,'.pi/agent/models.json'))), models);
  assert(!existsSync(join(home,'.pi/agent/settings.json')), 'Default model must not change');
  console.log(JSON.stringify({suite:'pi_bootstrap_real',status:'pass',pi:installed,bun:'1.4.5',package_install:'real',rerun:'pass',model_catalog:'pass',pty_handoff:'pass (--version)',real_inference:'not tested; no live server'}));
} finally { rmSync(temp,{recursive:true,force:true}); }
