// Runs every browser test against a running app and prints a summary.
//   npm run e2e                                  (dev server, http://127.0.0.1:5173)
//   BASE_URL=http://127.0.0.1:8000 npm run e2e   (production build served by FastAPI)
// Requires the backend to be up. Uses the system Chrome (CHROME_PATH or /usr/bin/google-chrome).
import { spawnSync } from 'node:child_process'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const out = mkdtempSync(join(tmpdir(), 'retinavision-e2e-'))
const suites = [
  ['Analysis flow · desktop', ['e2e/analyze.mjs', out, '1440', '900']],
  ['Analysis flow · mobile', ['e2e/analyze.mjs', out, '390', '844']],
  ['Uploads, recovery, mobile drawer', ['e2e/interactions.mjs', out]],
  ['CPU vs GPU page, simple and technical', ['e2e/gpulab.mjs', out]],
  ['Keyboard navigation', ['e2e/keyboard.mjs', out]],
  ['No horizontal overflow · 390 px', ['e2e/overflow.mjs', '390']],
  ['No horizontal overflow · 768 px', ['e2e/overflow.mjs', '768']],
]

const results = []
for (const [name, args] of suites) {
  const started = Date.now()
  const r = spawnSync(process.execPath, args, { encoding: 'utf8', timeout: 300_000 })
  const ok = r.status === 0
  results.push([name, ok, ((Date.now() - started) / 1000).toFixed(1)])
  console.log(`\n${ok ? '✔' : '✘'} ${name}`)
  process.stdout.write((r.stdout || '') + (r.stderr || ''))
}
console.log('\nSummary')
for (const [name, ok, s] of results) console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name} (${s} s)`)
console.log(`Screenshots: ${out}`)
process.exitCode = results.every(([, ok]) => ok) ? 0 : 1
