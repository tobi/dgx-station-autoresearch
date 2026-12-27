// Run only through scripts/run_test_cycle.sh --command.
// Exercises the installer in disposable homes; no user shell/config changes.
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, readdirSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';

const repo = resolve(import.meta.dirname, '..');
const temp = mkdtempSync(join(tmpdir(), 'pi-bootstrap-'));
const realBun = process.execPath;
const quote = s => `'${s.replaceAll("'", "'\\''")}'`;
let checks = 0;
try {
  const home = join(temp, 'home with spaces');
  const fake = join(temp, 'fake-bin');
  mkdirSync(home); mkdirSync(fake);
  const env = { ...process.env, HOME: home, PATH: `${fake}:/usr/bin:/bin`, ZDOTDIR: join(home, 'zsh'), XDG_CONFIG_HOME: join(home, 'config'), TEST_LOG: join(temp, 'commands.log') };
  const models = {providers:{'ds-local':{baseUrl:'https://gb300.example.ts.net:8443/v1',api:'openai-responses',apiKey:'ds-local',models:[{id:'current',contextWindow:8192,maxTokens:4096,compat:{supportsMidConvoSystemMessages:true,supportsAdditionalTools:true}}]}}};
  const defaults = {defaultProvider:'ds-local',defaultModel:'current',enabledModels:['ds-local/current']};
  const script = readFileSync(join(repo, 'crates/ds-server/web/pi.sh'), 'utf8')
    .replaceAll('@@BUN_VERSION@@', '1.4.5')
    .replace('@@MODELS_JSON@@', JSON.stringify(models, null, 2)).replace('@@SETTINGS_JSON@@', JSON.stringify(defaults, null, 2));
  const installer = join(temp, 'pi.sh'); writeFileSync(installer, script);
  // Fake only external installation; execute settings merging with the real Bun.
  const mise = `#!/usr/bin/env bash
set -eu
printf '%s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == install ]]; then exit 0; fi
[[ "$1" == exec && "$2" == bun@1.4.5 && "$3" == -- && "$4" == bun ]]
shift 4
if [[ "$1" == install ]]; then
  mkdir -p node_modules/@earendil-works/pi-coding-agent/dist/bundle
  printf '%s\\n' 'console.log(JSON.stringify({argv:process.argv.slice(2),dir:process.env.PI_CODING_AGENT_DIR,cwd:process.cwd(),session:process.env.PI_CODING_AGENT_SESSION_DIR}));' > node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js
  exit 0
fi
exec ${quote(realBun)} "$@"
`;
  writeFileSync(join(temp, 'mise-stub'), mise, {mode:0o755});
  writeFileSync(join(fake, 'curl'), `#!/usr/bin/env bash
set -eu
[[ "$*" == *https://mise.run* ]]
while (( $# )); do if [[ "$1" == -o ]]; then shift; output="$1"; fi; shift; done
printf '%s\\n' '#!/usr/bin/env sh' 'cp ${quote(join(temp,'mise-stub'))} "$MISE_INSTALL_PATH"' 'chmod 755 "$MISE_INSTALL_PATH"' > "$output"
`, {mode:0o755});
  const run = (args = [], extra = {}) => spawnSync('/bin/bash', [installer, ...args], {env:{...env,...extra},cwd:temp,encoding:'utf8',timeout:30000});
  const pass = result => { assert.equal(result.status, 0, result.stdout + result.stderr); checks++; };
  pass(spawnSync('/bin/bash', ['-n', installer], {encoding:'utf8'}));
  pass(run()); // No mise in PATH: bootstrap branch.
  const root = join(home, '.pi-local');
  assert.deepEqual(JSON.parse(readFileSync(join(root,'models.json'))), models); checks++;
  assert.deepEqual(JSON.parse(readFileSync(join(root,'settings.json'))), defaults); checks++;
  assert(!existsSync(join(root,'.install-lock'))); checks++;
  const herdrSkill = join(root,'skills/herdr/SKILL.md');
  assert(existsSync(herdrSkill), 'Herdr skill must exist even without hc'); checks++;
  const initialSkill = readFileSync(herdrSkill,'utf8');
  const expansion = initialSkill.match(/!`([^`]+)`/)[1];
  const missingHc = spawnSync('/bin/bash', ['-c',expansion], {env,cwd:temp,encoding:'utf8'});
  pass(missingHc);
  assert(missingHc.stdout.includes('curl -fsSL https://releases.herdr.dev/app/install.sh | sh')); checks++;
  writeFileSync(join(fake,'hc'),'#!/bin/sh\nprintf "local hc instructions\\n"\n',{mode:0o755});
  const presentHc = spawnSync('/bin/bash', ['-c',expansion], {env,cwd:temp,encoding:'utf8'});
  pass(presentHc);
  assert.equal(presentHc.stdout,'local hc instructions\n'); checks++;
  // Detection must not execute hc or embed this host's CLI output at install time.
  writeFileSync(join(fake,'hc'),'#!/bin/sh\nexit 99\n',{mode:0o755});
  const files = [join(home,'.profile'),join(home,'.bashrc'),join(home,'zsh/.zprofile'),join(home,'zsh/.zshrc')];
  const before = files.map(file => readFileSync(file,'utf8'));
  writeFileSync(join(root,'settings.json'), JSON.stringify({...defaults,theme:'dark'}));
  writeFileSync(join(home,'.bash_profile'), '# custom login file\n');
  pass(run());
  const skill = readFileSync(herdrSkill,'utf8');
  assert(skill.startsWith('---\nname: herdr\ndescription:'));
  assert.equal(skill,initialSkill, 'Skill content must not depend on hc availability');
  assert(skill.includes('if command -v hc >/dev/null 2>&1; then hc --skill;'));
  for (const purpose of ['longer tasks','background servers','multiplexing','splits','talking to other terminals']) assert(skill.includes(purpose));
  checks++;
  pass(run());
  assert.equal(readFileSync(herdrSkill,'utf8'),skill, 'Herdr skill should be idempotent'); checks++;
  assert.deepEqual(files.map(file=>readFileSync(file,'utf8')),before); checks++;
  assert.equal(JSON.parse(readFileSync(join(root,'settings.json'))).theme,'dark'); checks++;
  assert(readFileSync(join(home,'.bash_profile'),'utf8').includes('# pi-local PATH')); checks++;
  assert(existsSync(join(home,'config/fish/conf.d/pi-local.fish'))); checks++;
  assert(!existsSync(join(root,'models.json.previous')), 'Unchanged model catalog must not create a backup'); checks++;
  const result = spawnSync(join(home,'.local/bin/pi-local'), ['-p','spaces & "$quoted"'], {env:{...env,PI_CODING_AGENT_SESSION_DIR:'/bad/inherited'},cwd:temp,encoding:'utf8'});
  pass(result);
  const launched = JSON.parse(result.stdout);
  assert.deepEqual(launched.argv, ['-p','spaces & "$quoted"']);
  assert.equal(launched.cwd,temp); assert.equal(launched.dir,root); assert.equal(launched.session,undefined); checks++;
  const normal = join(home,'.pi/agent/models.json');
  assert.deepEqual(JSON.parse(readFileSync(normal)), models); checks++;
  const previous = {providers:{other:{baseUrl:'https://elsewhere.invalid'},vllm:models.providers['ds-local'],'ds-local':{
    ...models.providers['ds-local'], apiKey:'secret', models:[{id:'extra'}, {id:'current', compat:{special:true}}]
  }}};
  writeFileSync(normal,JSON.stringify(previous));
  const managed = join(home, 'managed'); writeFileSync(managed, 'do not edit');
  rmSync(files[0]); symlinkSync(managed,files[0]);
  rmSync(files[1]); mkdirSync(files[1]);
  const blocked = {ZDOTDIR:managed,XDG_CONFIG_HOME:managed};
  pass(run([],blocked));
  const updated = JSON.parse(readFileSync(normal));
  assert.deepEqual(Object.keys(updated.providers),['other','vllm','ds-local']);
  assert.deepEqual(updated.providers.other,previous.providers.other);
  assert.deepEqual(updated.providers.vllm,previous.providers.vllm);
  assert.equal(updated.providers['ds-local'].apiKey,'secret');
  assert.deepEqual(updated.providers['ds-local'].models[0],{id:'extra'});
  assert.deepEqual(updated.providers['ds-local'].models[1].compat,{special:true,supportsMidConvoSystemMessages:true,supportsAdditionalTools:true});
  assert.equal(readFileSync(managed,'utf8'),'do not edit'); checks++;
  const backups = () => readdirSync(join(home,'.pi/agent')).filter(n=>n.startsWith('models.json.before-'));
  assert.equal(backups().length,1); pass(run([],blocked)); assert.equal(backups().length,1); checks++;
  for (const value of ['{broken', JSON.stringify({providers:{'ds-local':previous.providers.other}})]) {
    writeFileSync(normal,value); pass(run([],blocked)); assert.equal(readFileSync(normal,'utf8'),value); checks++;
  }
  const badSettings = '{broken'; writeFileSync(join(root,'settings.json'),badSettings);
  const failed = run(); assert.notEqual(failed.status,0); checks++;
  assert.equal(readFileSync(join(root,'settings.json'),'utf8'),badSettings); checks++;
  assert(!existsSync(join(root,'.install-lock')));
  assert(!readdirSync(root).some(name=>name.startsWith('.install.'))); checks++;
  mkdirSync(join(root,'.install-lock'));
  assert.notEqual(run().status,0); checks++;
  rmSync(join(root,'.install-lock'),{recursive:true});
  writeFileSync(join(fake,'uname'),'#!/bin/sh\nprintf Windows\\n\n',{mode:0o755});
  assert.notEqual(run().status,0); checks++;
  console.log(JSON.stringify({suite:'pi_bootstrap_shell',status:'pass',checks,external_installs:'stubbed',settings_merge:'real Bun',interactive_launch:'not tested here (no TTY)'}));
} finally { rmSync(temp,{recursive:true,force:true}); }
