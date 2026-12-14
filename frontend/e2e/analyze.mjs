// End-to-end: upload a photo → validation → run analysis → it is validated and analyzed on its own → screenshots of each section.
import { chromium } from 'playwright-core'

const out = process.argv[2] ?? '.'
const width = Number(process.argv[3] ?? 1440)
const height = Number(process.argv[4] ?? 900)
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 })
const errors = []
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
page.on('pageerror', (e) => errors.push(String(e)))
const t0 = Date.now()
const log = (msg) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] ${msg}`)

await page.goto(`${base}/analyze`, { waitUntil: 'networkidle' })
// Step 1 is upload only: no photo folder or sample picker.
if ((await page.getByRole('list', { name: 'Images' }).count()) !== 0) throw new Error('the image folder should be gone')
await page.screenshot({ path: `${out}/an-start.png` })
await page.locator('input[type=file]').first().setInputFiles('../backend/assets/samples/IDRiD_008.jpg')
await page.getByText('Validated', { exact: true }).first().waitFor({ timeout: 30000 })
log('image uploaded and validated')
const run = page.getByRole('button', { name: /^Run analysis$/ })
await run.click()
log('run clicked')
// Duplicate-submission guard: the button must be disabled while running.
const disabledWhileRunning = await page.getByRole('button', { name: /…$/ }).first().isDisabled().catch(() => 'n/a')
log(`button disabled while running: ${disabledWhileRunning}`)
await page.getByRole('heading', { name: 'Analysis summary' }).waitFor({ timeout: 120000 })
log('results ready (simple view)')
const speed = await page.getByText(/handled this image .* faster than the CPU/).first().textContent()
log(`simple speed result: ${speed}`)
await page.waitForTimeout(1200)
for (const id of ['upload', 'preprocessing', 'prediction', 'explanation', 'performance', 'results']) {
  await page.evaluate((i) => document.getElementById(i)?.scrollIntoView({ block: 'start' }), id)
  await page.waitForTimeout(500)
  await page.screenshot({ path: `${out}/an-${id}.png` })
}
// Technical details: the hint at the end of the page turns them on.
await page.getByRole('button', { name: 'Show technical details' }).click()
await page.getByText('Explain the score for').waitFor({ timeout: 10000 })
log('technical details shown')
// Interact with Grad-CAM: switch target class and wait for the real response.
await page.evaluate(() => document.getElementById('explanation')?.scrollIntoView({ block: 'start' }))
await page.getByRole('button', { name: /^Severe NPDR/ }).click()
await page.getByText(/score for “Severe NPDR”/).waitFor({ timeout: 30000 })
log('gradcam retargeted to Severe NPDR')
await page.getByRole('radio', { name: 'Compare slider' }).click()
await page.waitForTimeout(400)
await page.screenshot({ path: `${out}/an-compare.png` })
const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
log(`horizontal overflow: ${overflow}px`)
if (errors.length) { console.log('CONSOLE ERRORS:\n' + errors.join('\n')); process.exitCode = 1 }
await browser.close()
