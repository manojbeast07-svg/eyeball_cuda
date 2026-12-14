// Screenshot helper: node e2e/shot.mjs <path> <outfile> [width] [height] [fullPage]
import { chromium } from 'playwright-core'

const [, , path = '/', out = 'shot.png', width = '1440', height = '900', full = 'true'] = process.argv
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: Number(width), height: Number(height) }, deviceScaleFactor: 1 })
const errors = []
page.on('console', (msg) => { if (msg.type() === 'error') errors.push(msg.text()) })
page.on('pageerror', (err) => errors.push(String(err)))
await page.goto(base + path, { waitUntil: 'networkidle' })
await page.waitForTimeout(Number(process.env.WAIT ?? 1500))
await page.screenshot({ path: out, fullPage: full === 'true' })
if (errors.length) console.log('CONSOLE ERRORS:\n' + errors.join('\n'))
await browser.close()
console.log('saved', out)
