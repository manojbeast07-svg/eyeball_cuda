// Keyboard-only walk: records the tab order and screenshots the focus ring on key controls.
import { chromium } from 'playwright-core'

const out = process.argv[2] ?? '.'
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
// The device radio group is part of the technical view.
await page.addInitScript(() => localStorage.setItem('retinavision.technical', '1'))
await page.goto(`${base}/analyze`, { waitUntil: 'networkidle' })
await page.waitForTimeout(1500)
const stops = []
for (let i = 0; i < 22; i++) {
  await page.keyboard.press('Tab')
  const info = await page.evaluate(() => {
    const el = document.activeElement
    if (!el) return 'none'
    const label = el.getAttribute('aria-label') || el.textContent?.trim().replace(/\s+/g, ' ').slice(0, 48) || ''
    const outline = getComputedStyle(el).outlineStyle
    return `${el.tagName.toLowerCase()}${el.getAttribute('role') ? `[${el.getAttribute('role')}]` : ''} "${label}" outline=${outline}`
  })
  stops.push(info)
  if (i === 0) await page.screenshot({ path: `${out}/kb-skip.png`, clip: { x: 0, y: 0, width: 700, height: 120 } })
  if (info.includes('Upload a retinal image')) {
    await page.keyboard.press('Enter') // opens the native file chooser (cannot be screenshotted); just ensure no error
  }
}
console.log(stops.map((s, i) => `${String(i + 1).padStart(2)} ${s}`).join('\n'))
// Move the device radio group with arrows, then keyboard-pick a photo: Enter analyzes it.
await page.getByRole('radio', { name: /CUDA GPU/ }).focus()
await page.keyboard.press('ArrowRight')
const checked = await page.getByRole('radio', { name: /CPU/ }).getAttribute('aria-checked')
console.log('arrow key moved device to CPU:', checked)
await page.getByRole('radio', { name: /CPU/ }).screenshot({ path: `${out}/kb-radio.png` })
// Choose a photo (the native file dialog cannot be driven), then start the analysis from the keyboard.
await page.locator('input[type=file]').first().setInputFiles('../backend/assets/samples/IDRiD_008.jpg')
await page.getByText('Validated', { exact: true }).first().waitFor({ timeout: 30000 })
const run = page.getByRole('button', { name: /^Run analysis$/ })
await run.focus()
await page.waitForTimeout(800) // smooth scrolling
// The focused button must not hide under the sticky stage tracker.
const runTop = await run.evaluate((el) => el.getBoundingClientRect().top)
const trackerBottom = await page.getByRole('link', { name: /^Eye image:/ }).evaluate((el) => {
  while (el && getComputedStyle(el).position !== 'sticky') el = el.parentElement
  return el ? el.getBoundingClientRect().bottom : 0
})
console.log(`focused Run button top ${Math.round(runTop)} px, stage tracker bottom ${Math.round(trackerBottom)} px`)
if (runTop < trackerBottom) throw new Error('focused Run button is hidden under the sticky stage tracker')
await page.screenshot({ path: `${out}/kb-run.png` })
await page.keyboard.press('Enter')
await page.getByRole('heading', { name: 'Analysis summary' }).waitFor({ timeout: 60000 })
console.log('Enter on Run analysis analyzed the image')
await browser.close()
