// Captures the README screenshots from the running production build (FastAPI serving frontend/dist).
import { chromium } from 'playwright-core'

const out = process.argv[2]
const base = process.env.BASE_URL ?? 'http://127.0.0.1:8000'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
const errors = []
page.on('pageerror', (e) => errors.push(String(e)))
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })

await page.goto(`${base}/`, { waitUntil: 'networkidle' })
await page.waitForTimeout(3000)
await page.screenshot({ path: `${out}/overview.png` })

await page.goto(`${base}/analyze`, { waitUntil: 'networkidle' })
await page.locator('input[type=file]').first().setInputFiles('../backend/assets/samples/IDRiD_006.jpg')
await page.getByText('Validated', { exact: true }).first().waitFor({ timeout: 30000 })
await page.getByRole('button', { name: /^Run analysis$/ }).click()
await page.getByRole('heading', { name: 'Analysis summary' }).waitFor({ timeout: 60000 })
await page.evaluate(() => document.getElementById('explanation')?.scrollIntoView({ block: 'start' }))
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/analyze-gradcam.png` })
await page.evaluate(() => document.getElementById('preprocessing')?.scrollIntoView({ block: 'start' }))
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/analyze-preprocessing.png` })
await page.evaluate(() => document.getElementById('performance')?.scrollIntoView({ block: 'start' }))
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/analyze-speed.png` })

await page.goto(`${base}/gpu-lab`, { waitUntil: 'networkidle' })
await page.getByRole('heading', { name: 'Each speed-up, one at a time' }).waitFor()
await page.evaluate(() => document.getElementById('ladder')?.scrollIntoView({ block: 'start' }))
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/gpu-lab.png` })

console.log(errors.length ? 'ERRORS:\n' + errors.join('\n') : 'no console errors')
await browser.close()
