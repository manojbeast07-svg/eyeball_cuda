// Finds elements whose right edge extends past their nearest card / the viewport at a given width.
import { chromium } from 'playwright-core'

const width = Number(process.argv[2] ?? 390)
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width, height: 900 } })
for (const technical of [false, true]) {
await page.goto(base + '/', { waitUntil: 'domcontentloaded' })
await page.evaluate((on) => localStorage.setItem('retinavision.technical', on ? '1' : '0'), technical)
for (const path of ['/', '/analyze', '/gpu-lab', '/about']) {
  await page.goto(base + path, { waitUntil: 'networkidle' })
  await page.waitForTimeout(1200)
  if (path === '/analyze') {
    await page.locator('input[type=file]').first().setInputFiles('../backend/assets/samples/IDRiD_008.jpg')
    await page.getByText('Validated', { exact: true }).first().waitFor({ timeout: 30000 })
    await page.getByRole('button', { name: /^Run analysis$/ }).click()
    await page.getByRole('heading', { name: 'Analysis summary' }).waitFor({ timeout: 60000 })
  }
  // Open every table view to test those too.
  for (const tab of await page.getByRole('radio', { name: 'Table' }).all()) await tab.click().catch(() => {})
  await page.waitForTimeout(300)
  const offenders = await page.evaluate((vw) => {
    const out = []
    for (const el of document.querySelectorAll('main *')) {
      const r = el.getBoundingClientRect()
      if (r.width === 0 || r.height === 0) continue
      // Decorative (aria-hidden) layers and SVG internals (clipped by their viewport) cannot cause visible overflow.
      if (el.closest('[aria-hidden="true"]') || (el.ownerSVGElement && el.tagName.toLowerCase() !== 'svg')) continue
      // Skip content inside horizontal scroll containers (intentional).
      let p = el.parentElement, scrolled = false
      while (p && p.tagName !== 'MAIN') { const ox = getComputedStyle(p).overflowX; if (ox === 'auto' || ox === 'scroll') { scrolled = true; break } p = p.parentElement }
      if (scrolled) continue
      if (r.right > vw + 1) out.push(`${el.tagName.toLowerCase()}.${String(el.className).slice(0, 60)} right=${Math.round(r.right)}`)
    }
    return out.slice(0, 8)
  }, width)
  console.log(technical ? 'technical' : 'simple', path, offenders.length ? offenders : 'ok')
  if (offenders.length) process.exitCode = 1
}
}
await browser.close()
