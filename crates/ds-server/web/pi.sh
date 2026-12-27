#!/usr/bin/env bash
# Served with this server's models and URL embedded. Linux/macOS, no sudo.
# Read the complete function before doing anything when invoked via curl | bash.
set -euo pipefail

main() {
  case "$(uname -s)" in
    Linux|Darwin) ;;
    *) printf 'pi-local supports Linux and macOS (Windows: use WSL).\n' >&2; return 1 ;;
  esac
  command -v curl >/dev/null || { printf 'curl is required.\n' >&2; return 1; }
  local root="$HOME/.pi-local" bin="$HOME/.local/bin" stage
  umask 077
  mkdir -p "$root" "$bin"
  if ! mkdir "$root/.install-lock" 2>/dev/null; then
    printf 'Another install is active. If interrupted, remove ~/.pi-local/.install-lock and retry.\n' >&2
    return 1
  fi
  stage="$(mktemp -d "$root/.install.XXXXXX")"
  # Expand quoted paths now: function-local variables are gone on normal exit.
  # shellcheck disable=SC2064
  trap "rm -rf -- $(printf '%q' "$stage"); rmdir $(printf '%q' "$root/.install-lock")" EXIT
  export PATH="$bin:$PATH"

  if ! command -v mise >/dev/null; then
    printf 'Installing mise…\n'
    curl -fsSL --connect-timeout 15 --max-time 120 https://mise.run -o "$stage/mise-install.sh"
    MISE_INSTALL_PATH="$bin/mise" MISE_INSTALL_HELP=0 sh "$stage/mise-install.sh"
  fi
  printf 'Setting up Bun @@BUN_VERSION@@ and the latest Pi…\n'
  # Explicit tool version: do not change the user's global mise configuration.
  (cd "$root" && mise install bun@@@BUN_VERSION@@)
  mkdir -p "$root/runtime"
  tee "$root/runtime/package.json" >/dev/null <<'PI_LOCAL_PACKAGE'
{"private":true,"dependencies":{"@earendil-works/pi-coding-agent":"latest"}}
PI_LOCAL_PACKAGE
  # Pi ships often: drop the old lock so every run resolves the current npm release.
  rm -f "$root/runtime/bun.lock" "$root/runtime/bun.lockb"
  (cd "$root/runtime" && mise exec bun@@@BUN_VERSION@@ -- bun install --ignore-scripts)
  local cli="$root/runtime/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
  [[ -f "$cli" ]] || { printf 'Pi package is missing its CLI.\n' >&2; return 1; }
  # Exercise the actual Bun runtime before publishing the launcher/configuration.
  (cd "$root" && PI_CODING_AGENT_DIR="$root" PI_OFFLINE=1 PI_SKIP_VERSION_CHECK=1 mise exec bun@@@BUN_VERSION@@ -- bun --no-install "$cli" --version)

  tee "$stage/models.json" >/dev/null <<'PI_LOCAL_MODELS'
@@MODELS_JSON@@
PI_LOCAL_MODELS
  tee "$stage/defaults.json" >/dev/null <<'PI_LOCAL_DEFAULTS'
@@SETTINGS_JSON@@
PI_LOCAL_DEFAULTS
  # Keep user preferences, but reset the model selection to this server's catalog.
  (cd "$root" && mise exec bun@@@BUN_VERSION@@ -- bun --no-install -e '
    const fs = require("node:fs");
    const [root, stage] = process.argv.slice(1);
    const path = root + "/settings.json";
    const old = fs.existsSync(path) ? JSON.parse(fs.readFileSync(path, "utf8")) : {};
    const defaults = JSON.parse(fs.readFileSync(stage + "/defaults.json", "utf8"));
    const settings = {...old, ...defaults};
    if (defaults.compaction) settings.compaction = {...old.compaction, ...defaults.compaction,
      modelOverrides: {...old.compaction?.modelOverrides, ...defaults.compaction.modelOverrides}};
    fs.writeFileSync(stage + "/settings.json", JSON.stringify(settings, null, 2) + "\n");
  ' "$root" "$stage")

  tee "$stage/pi-local" >/dev/null <<'PI_LOCAL_LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PI_CODING_AGENT_DIR="$HOME/.pi-local"
# Do not inherit another Pi session's storage or package paths.
unset PI_CODING_AGENT_SESSION_DIR PI_PACKAGE_DIR PI_SELF_UPDATE_COMMAND
export PI_OFFLINE=1
export PI_SKIP_VERSION_CHECK=1
# Use pi-local's pinned runtime, not a Node shebang or a global Pi installation.
exec mise exec bun@@@BUN_VERSION@@ -- bun --no-install "$HOME/.pi-local/runtime/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js" "$@"
PI_LOCAL_LAUNCHER
  for file in models.json settings.json; do
    if [[ -f "$root/$file" ]] && ! cmp -s "$root/$file" "$stage/$file"; then
      cp -p "$root/$file" "$root/$file.previous"
    fi
    mv -f "$stage/$file" "$root/$file"
  done
  # Stage on the destination filesystem for an atomic executable replacement.
  local launcher
  launcher="$(mktemp "$bin/.pi-local.XXXXXX")"
  cp "$stage/pi-local" "$launcher"
  chmod 755 "$launcher"
  mv -f "$launcher" "$bin/pi-local"

  # Register with standard Pi too. Never replace a provider for another server,
  # move credentials between origins, or change normal Pi's default/allowlist.
  cat > "$stage/register.mjs" <<'PI_NORMAL_REGISTER'
import fs from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
const dir = join(process.env.HOME, '.pi', 'agent');
const path = join(dir, 'models.json');
const read = file => fs.readFileSync(file, 'utf8');
const incoming = JSON.parse(read(process.argv[2])).providers['ds-local'];
const record = x => x && typeof x === 'object' && !Array.isArray(x);
const url = p => typeof p?.baseUrl === 'string' ? p.baseUrl.replace(/\/+$/, '') : null;
fs.mkdirSync(dir, {recursive: true, mode: 0o700});
const stat = fs.lstatSync(path, {throwIfNoEntry: false});
if (stat && !stat.isFile()) throw Error('not a regular models.json');
const original = stat ? read(path) : null;
const config = original === null ? {} : JSON.parse(original);
if (!record(config)) throw Error('invalid catalog');
if (config.providers === undefined) config.providers = {};
const providers = config.providers;
if (!record(providers)) throw Error('invalid providers');
const key = 'ds-local';
if (!Object.hasOwn(providers, key)) {
  providers[key] = incoming;
} else {
  const existing = providers[key];
  if (url(existing) !== url(incoming) || existing.api !== incoming.api)
    throw Error('provider name already in use');
  if (existing.models === undefined) existing.models = [];
  if (!Array.isArray(existing.models)) throw Error('invalid models');
  for (const model of incoming.models) {
    const old = existing.models.find(m => m.id === model.id);
    if (old) Object.assign(old, model, {compat: {...old.compat, ...model.compat}});
    else existing.models.push(model);
  }
}
const next = JSON.stringify(config, null, 2) + '\n';
if (original !== next) {
  const tmp = `${path}.${randomUUID()}.tmp`;
  try {
    fs.writeFileSync(tmp, next, {flag:'wx', mode:0o600});
    if (original !== null) {
      if (read(path) !== original) throw Error('catalog changed during install');
      fs.writeFileSync(`${path}.before-pi-local-${randomUUID()}`, original, {flag:'wx',mode:0o600});
      fs.renameSync(tmp, path);
    } else fs.linkSync(tmp, path);
  } finally { fs.rmSync(tmp, {force:true}); }
}
console.log(`Registered ${key}/current in ${path}`);
PI_NORMAL_REGISTER
  (cd "$root" && mise exec bun@@@BUN_VERSION@@ -- bun --no-install "$stage/register.mjs" "$root/models.json") 2>/dev/null ||
    printf 'Skipped normal Pi catalog (unwritable, invalid or conflicting). pi-local is unaffected.\n' >&2

  # Keep variables literal for expansion by future shells.
  # shellcheck disable=SC2016
  local path_line='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac'
  append_path() {
    local file="$1" line
    [[ ! -L "$file" && ( ! -e "$file" || -f "$file" ) ]] || return 0
    if [[ -f "$file" ]]; then
      while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" == '# pi-local PATH' ]]; then return 0; fi
      done < "$file" || return 0
    fi
    printf '\n# pi-local PATH\n%s\n' "$path_line" >> "$file"
  }
  # Shell integration is optional, including on hosts with managed dotfiles.
  add_path() { append_path "$1" 2>/dev/null || :; }
  add_path "$HOME/.profile"
  add_path "$HOME/.bashrc"
  # Bash login shells ignore .profile if either of these exists.
  if [[ -f "$HOME/.bash_profile" ]]; then add_path "$HOME/.bash_profile";
  elif [[ -f "$HOME/.bash_login" ]]; then add_path "$HOME/.bash_login"; fi
  local zdir="${ZDOTDIR:-$HOME}"
  mkdir -p "$zdir" 2>/dev/null || :
  add_path "$zdir/.zprofile"
  add_path "$zdir/.zshrc"
  local fishdir="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d"
  if mkdir -p "$fishdir" 2>/dev/null && [[ ! -e "$fishdir/pi-local.fish" ]]; then
    # shellcheck disable=SC2016
    (set -C; printf 'fish_add_path --global "$HOME/.local/bin"\n' > "$fishdir/pi-local.fish") 2>/dev/null || :
  fi

  mkdir -p "$root/skills/herdr"
  tee "$stage/herdr-SKILL.md" >/dev/null <<'PI_LOCAL_HERDR_SKILL'
---
name: herdr
description: Use Herdr via hc for running longer tasks, background servers, terminal multiplexing, creating and managing splits, and talking to other terminals on this machine. Use when work should continue in another terminal or needs coordination across panes.
---

# Herdr

Check for hc and load its instructions before operating terminals on this machine:

!`if command -v hc >/dev/null 2>&1; then hc --skill; else printf '%s\n' 'hc is not installed. Run: curl -fsSL https://releases.herdr.dev/app/install.sh | sh'; fi`

If the command above is not expanded automatically, run that same shell command with the shell tool and follow its output. If hc is missing, use the displayed installer command to set up Herdr, then run `hc --skill` to load its instructions.
PI_LOCAL_HERDR_SKILL
  mv -f "$stage/herdr-SKILL.md" "$root/skills/herdr/SKILL.md"
  printf 'Added Herdr skill (includes setup instructions when hc is missing).\n'

  printf '\nReady. Run pi-local from any project. Config: ~/.pi-local\n'
  rm -rf -- "$stage"
  rmdir "$root/.install-lock"
  trap - EXIT
  if [[ -t 1 ]] && { true </dev/tty; } 2>/dev/null; then
    # curl owns stdin in the one-liner; reconnect Pi to the controlling terminal.
    exec "$bin/pi-local" "$@" </dev/tty
  else
    printf 'No interactive terminal; installation complete. Run pi-local in a terminal to start.\n'
  fi
}

main "$@"
