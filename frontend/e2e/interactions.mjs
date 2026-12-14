// Real file-picker uploads, the image-lost recovery path, and the mobile navigation drawer.
import { writeFileSync } from 'node:fs'
import { chromium } from 'playwright-core'

const out = process.argv[2] ?? '.'
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const errors = []
const check = (cond, msg) => { console.log(`${cond ? 'PASS' : 'FAIL'}  ${msg}`); if (!cond) process.exitCode = 1 }

// ---------------------------------------------------------------- file picker
let page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
page.on('pageerror', (e) => errors.push(String(e)))
let imageId = null
page.on('response', async (res) => {
  if (res.url().endsWith('/api/images') && res.request().method() === 'POST' && res.status() === 201) imageId = (await res.json()).image_id
})
await page.goto(`${base}/analyze`, { waitUntil: 'networkidle' })

writeFileSync(`${out}/notes.txt`, 'definitely not an image')
await page.locator('input[type=file]').first().setInputFiles(`${out}/notes.txt`)
await page.getByText('This image was rejected').waitFor({ timeout: 10000 })
const rejection = await page.getByRole('alert').first().textContent()
check(/JPEG or PNG/.test(rejection ?? ''), `non-image rejected with a clear message: “${rejection?.trim().slice(0, 90)}”`)
check((await page.getByRole('button', { name: /Retry validate/ }).count()) === 0, 'no pointless retry offered for a rejected file')
check(await page.getByRole('link', { name: 'Choose a different image' }).isVisible(), 'recovery action points to choosing another image')

await page.locator('input[type=file]').first().setInputFiles('../backend/assets/benchmark/IDRiD_001.jpg')
await page.getByText('Validated', { exact: true }).first().waitFor({ timeout: 30000 })
const dims = await page.getByText(/4288 × 2848 px/).first().isVisible()
check(dims, 'full-resolution 4288 × 2848 upload validated and its dimensions shown')
await page.getByRole('button', { name: /^Run analysis$/ }).click()
await page.getByRole('heading', { name: 'Analysis summary' }).waitFor({ timeout: 60000 })
check(true, 'analysis of the uploaded file completed all stages')
await page.evaluate(() => document.getElementById('upload')?.scrollIntoView({ block: 'start', behavior: 'instant' }))
await page.waitForTimeout(400)
await page.screenshot({ path: `${out}/int-upload-fov.png` })

// ------------------------------------------------------- lost image → recovery
const del = await page.request.delete(`${base}/api/images/${imageId}`)
check(del.status() === 204, `server-side copy deleted (HTTP ${del.status()})`)
await page.getByRole('button', { name: /Run analysis again/ }).click()
const retry = page.getByRole('button', { name: 'Re-upload and retry' }).first()
await retry.waitFor({ timeout: 20000 })
const failText = await page.getByRole('alert').first().textContent()
check(/no longer on the server/.test(failText ?? ''), 'failure explains that the server lost the image')
await retry.click()
await page.getByRole('heading', { name: 'Analysis summary' }).waitFor({ timeout: 60000 })
check(true, 're-upload and retry completed the analysis')

// ------------------------------------------------- keyboard zoom & pan (Grad-CAM)
await page.evaluate(() => document.getElementById('explanation')?.scrollIntoView({ block: 'start', behavior: 'instant' }))
const panel = page.getByRole('group', { name: /^Heatmap on the image, zoom/ })
await panel.focus()
await page.keyboard.press('+')
await page.keyboard.press('+')
check(/zoom 225%/.test((await panel.getAttribute('aria-label')) ?? ''), 'keyboard + + zooms the synchronized panels to 225%')
const layer = panel.locator('div').first()
const before = await layer.getAttribute('style')
await page.keyboard.press('ArrowRight')
await page.keyboard.press('ArrowDown')
check(before !== (await layer.getAttribute('style')), 'arrow keys pan the zoomed view')
const sibling = page.getByRole('group', { name: /^Image the AI sees, zoom 225%/ })
check((await sibling.count()) === 1, 'the other panels follow the same zoom')
await page.keyboard.press('0')
check(/zoom 100%/.test((await panel.getAttribute('aria-label')) ?? ''), '0 resets the zoom')
check((await page.title()) === 'Analyze Image · RetinaVisionAI', `route title set (“${await page.title()}”)`)
await page.close()

// ------------------------------------------------------------- mobile drawer
page = await browser.newPage({ viewport: { width: 390, height: 844 } })
page.on('pageerror', (e) => errors.push(String(e)))
await page.goto(`${base}/`, { waitUntil: 'networkidle' })
const menu = page.getByRole('button', { name: 'Open navigation' })
await menu.click()
const dialog = page.getByRole('dialog', { name: 'Navigation' })
await dialog.waitFor()
await page.waitForTimeout(400)
await page.screenshot({ path: `${out}/int-drawer.png` })
await page.keyboard.press('Escape')
await dialog.waitFor({ state: 'detached' })
const focusBack = await page.evaluate(() => document.activeElement?.getAttribute('aria-controls'))
check(focusBack === 'mobile-nav', 'Escape closes the drawer and returns focus to the menu button')
await menu.click()
check((await dialog.getByRole('link', { name: 'Accuracy' }).count()) === 0, 'Accuracy is not in the simple menu')
await dialog.getByRole('link', { name: 'CPU vs GPU' }).click()
await page.waitForURL(/gpu-lab/)
const closed = await dialog.waitFor({ state: 'detached', timeout: 3000 }).then(() => true, () => false)
check(closed, 'navigating from the drawer closes it')
check((await page.title()) === 'CPU vs GPU · RetinaVisionAI', 'page title follows navigation')
await page.close()

if (errors.length) console.log('PAGE ERRORS:\n' + errors.join('\n'))
await browser.close()
