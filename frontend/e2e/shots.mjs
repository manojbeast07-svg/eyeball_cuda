// Viewport screenshots at several scroll offsets: node e2e/shots.mjs <path> <prefix> <width> <height> <offsets,...>
import { chromium } from 'playwright-core'

const [, , path = '/', prefix = 'shot', width = '390', height = '844', offsets = '0'] = process.argv
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: Number(width), height: Number(height) }, deviceScaleFactor: 2 })
const errors = []
page.on('console', (msg) => { if (msg.type() === 'error') errors.push(msg.text()) })
page.on('pageerror', (err) => errors.push(String(err)))
await page.goto(base + path, { waitUntil: 'networkidle' })
await page.waitForTimeout(Number(process.env.WAIT ?? 1500))
for (const y of offsets.split(',').map(Number)) {
  await page.evaluate((top) => window.scrollTo(0, top), y)
  await page.waitForTimeout(400)
  await page.screenshot({ path: `${prefix}-${y}.png` })
}
const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
console.log('horizontal overflow px:', overflow)
if (errors.length) console.log('CONSOLE ERRORS:\n' + errors.join('\n'))
await browser.close()
