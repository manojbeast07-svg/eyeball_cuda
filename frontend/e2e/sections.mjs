// Screenshot specific sections: node e2e/sections.mjs <path> <out> <id[,id...]>
import { chromium } from 'playwright-core'
const [, , path, out, ids] = process.argv
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
await page.goto(base + path, { waitUntil: 'networkidle' })
await page.waitForTimeout(1500)
for (const id of ids.split(',')) {
  await page.evaluate((i) => document.getElementById(i)?.scrollIntoView({ block: 'start', behavior: 'instant' }), id)
  await page.waitForTimeout(800)
  const y = await page.evaluate(() => [window.scrollY, document.documentElement.scrollHeight, document.querySelector('aside')?.getBoundingClientRect().top])
  console.log(id, 'scrollY/height/asideTop', y)
  await page.screenshot({ path: `${out}-${id}.png` })
}
await browser.close()
