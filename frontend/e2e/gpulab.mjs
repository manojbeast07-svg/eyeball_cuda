// CPU vs GPU page: the benchmark lab (visible in both views), the quick speed test, then the technical view (log scale,
// per-image latency, table view, "Inside the GPU" race and demos).
import { chromium } from 'playwright-core'

const out = process.argv[2] ?? '.'
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
const errors = []
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
page.on('pageerror', (e) => errors.push(String(e)))
await page.goto(`${base}/gpu-lab`, { waitUntil: 'networkidle' })
// Simple view: the step-by-step ladder and the photo-size chart, nothing else.
await page.getByRole('heading', { name: 'Each speed-up, one at a time' }).waitFor()
const ladder = page.locator('section[aria-labelledby="ladder"]')
for (const name of ['CPU', 'Basic GPU', '+ GPU opens the images', '+ Custom GPU program', '+ 16-bit maths', '+ Planned work']) {
  if ((await ladder.getByText(name, { exact: true }).count()) !== 1) throw new Error(`missing ladder step: ${name}`)
}
const measured = await ladder.getByText(/ per image$/).count()
if (measured) {
  if (measured !== 6) throw new Error(`expected 6 measured ladder steps, saw ${measured}`)
  const chart = page.getByRole('heading', { name: /by image size$/ }).locator('xpath=ancestor::div[contains(@class,"card")][1]')
  if ((await chart.locator('.recharts-line').count()) !== 3) throw new Error('image-size chart should draw CPU, basic GPU and enhanced GPU')
  await page.getByRole('radio', { name: 'Times faster' }).click()
  await chart.getByRole('radio', { name: 'Table' }).click()
  const sizeRows = await page.locator('table caption:text("Time to grade one image by image size")').locator('xpath=..').locator('tbody tr').count()
  console.log(`speed test: 6 ladder steps, ${sizeRows} image sizes · ${(await page.getByText(/faster than the CPU at every size/).first().textContent()).slice(0, 60)}…`)
  if (sizeRows !== 6) throw new Error(`expected 6 image sizes, saw ${sizeRows}`)
} else {
  console.log('speed test: not measured on this server yet')
}
// The benchmark lab (showcase + measured performance) is on the page without the Technical details switch.
for (const [what, n] of [
  ['Run CPU vs GPU button', await page.getByRole('button', { name: /^(Run CPU vs GPU|Measure again)$/ }).count()],
  ['batch-size picker', await page.getByRole('radiogroup', { name: 'Batch size for the showcase' }).getByRole('radio').count()],
]) {
  if (!n) throw new Error(`benchmark lab: ${what} missing in the simple view`)
}
console.log('benchmark lab visible without Technical details')
if ((await page.getByRole('button', { name: 'Run benchmark' }).count()) !== 0) throw new Error('the experiment form should be gone (showcase only)')
if ((await page.getByText('Image-preparation kernel: threads per block').count()) !== 0) throw new Error('the threads-per-block card should be gone')
if ((await page.getByRole('link', { name: 'Accuracy' }).count()) !== 0) throw new Error('Accuracy listed in the simple menu')
await page.screenshot({ path: `${out}/gl-simple.png`, fullPage: true })
// Technical view via the hint at the end of the page.
await page.getByRole('switch', { name: 'Technical details' }).click()
await page.getByText('Results by mode and batch size').first().waitFor()
if ((await page.getByRole('link', { name: 'Accuracy' }).count()) !== 0) throw new Error('Accuracy listed in the technical menu')
await page.goto(`${base}/evaluation`, { waitUntil: 'networkidle' })
await page.getByText('This page does not exist').waitFor({ timeout: 10000 })
console.log('Accuracy section: absent in both views; /evaluation shows the not-found page')
await page.goto(`${base}/gpu-lab`, { waitUntil: 'networkidle' })
await page.getByText('Results by mode and batch size').first().waitFor()
await page.getByRole('radio', { name: 'Log' }).click()
await page.getByRole('radio', { name: 'Per image', exact: true }).click()
// Results show one batch size at a time: pick a measured column in the matrix.
const column = page.getByRole('button', { name: /^batch \d+$/ }).first()
const batch = (await column.textContent()).trim().replace('batch ', '')
await column.click()
if ((await column.getAttribute('aria-pressed')) !== 'true') throw new Error('matrix column should select its batch size')
const picked = (await page.getByRole('radiogroup', { name: 'Batch size for the showcase' }).getByRole('radio', { checked: true }).textContent()).trim()
if (picked !== batch) throw new Error(`the batch-size picker should follow the matrix (${picked} vs ${batch})`)
console.log('results batch size:', batch)
await page.evaluate(() => document.getElementById('results')?.scrollIntoView({ block: 'start' }))
await page.waitForTimeout(600)
await page.screenshot({ path: `${out}/gl-log.png` })
await page.getByRole('heading', { name: 'Throughput vs batch size' }).locator('xpath=ancestor::div[contains(@class,"card")][1]').getByRole('radio', { name: 'Table' }).click()
await page.waitForTimeout(300)
const tableRows = await page.locator('table caption:text("Throughput (images per second) by mode and batch size")').locator('xpath=..').locator('tbody tr').count()
console.log('throughput table rows:', tableRows)
if (!tableRows) throw new Error('throughput table view is empty')
// End-to-end throughput: chart, stage shares and the table view (present when the run includes the throughput test).
const pipelineHeading = page.getByRole('heading', { name: 'End-to-end throughput, JPEG file → grade' })
if (await pipelineHeading.count()) {
  await pipelineHeading.scrollIntoViewIfNeeded()
  await page.waitForTimeout(400)
  await page.screenshot({ path: `${out}/gl-pipeline.png` })
  const stagesCard = page.getByRole('heading', { name: 'Where each path spends its time' }).locator('xpath=ancestor::div[contains(@class,"card")][1]')
  if ((await stagesCard.locator('.recharts-bar-rectangle').count()) === 0) throw new Error('stage share chart rendered no bars')
  await pipelineHeading.locator('xpath=ancestor::div[contains(@class,"card")][1]').getByRole('radio', { name: 'Table' }).click()
  const pipelineRows = await page.locator('table caption:text("End-to-end throughput per execution path")').locator('xpath=..').locator('tbody tr').count()
  console.log('pipeline table rows:', pipelineRows)
  if (pipelineRows !== 4) throw new Error(`expected 4 pipeline paths, saw ${pipelineRows}`)
} else {
  console.log('pipeline: not in the latest run')
}
// Inside the GPU: the speed-up race, then four cards, each with a hands-on demo and its measured number.
await page.evaluate(() => document.getElementById('inside-the-gpu')?.scrollIntoView({ block: 'start' }))
await page.waitForTimeout(600)
const inside = page.locator('section[aria-labelledby="inside-the-gpu"]')
if ((await page.getByText('What each optimization actually does').count()) !== 0) throw new Error('the old heading should be gone')
const demos = await inside.getByText('Try it', { exact: true }).count()
console.log(`inside the GPU: race + ${demos} demo cards`)
if (demos !== 4) throw new Error(`expected 4 demo cards, saw ${demos}`)
const raceButton = inside.getByRole('button', { name: /Race for 5 seconds/ })
if (await raceButton.count()) {
  await inside.getByRole('group', { name: 'Speed-ups switched on' }).getByRole('button').last().click()
  await raceButton.click()
  await inside.getByRole('button', { name: 'Race again' }).waitFor({ timeout: 10000 })
  console.log('race:', (await inside.getByText(/In 5 seconds the CPU graded/).textContent()).trim())
}
await inside.getByLabel('Type a number').fill('70000')
if (!/too big/.test(await inside.getByText(/too big \(max 65,504\)/).textContent())) throw new Error('70000 should overflow 16-bit')
await inside.getByRole('button', { name: 'Merge steps' }).click()
await inside.getByRole('list', { name: 'Merged steps' }).waitFor()
await page.screenshot({ path: `${out}/gl-inside.png` })
if (errors.length) { console.log('CONSOLE ERRORS:\n' + errors.join('\n')); process.exitCode = 1 }
await browser.close()
