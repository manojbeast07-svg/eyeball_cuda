// Showcase: CPU vs basic GPU vs an enhanced GPU that gains the five optimizations one at a time, in order, each one
// faster than the step before (real runs; adds them to the history).
import { chromium } from 'playwright-core'

const out = process.argv[2] ?? '.'
const base = process.env.BASE_URL ?? 'http://127.0.0.1:5173'
const api = process.env.API_URL ?? 'http://127.0.0.1:8000'
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome', args: ['--no-sandbox'] })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
const errors = []
page.on('pageerror', (e) => errors.push(String(e)))
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
const fail = (m) => { throw new Error(m) }
const t0 = Date.now()
const log = (m) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s] ${m}`)
const idle = async () => {
  await page.waitForTimeout(1500)
  for (;;) {
    if (!(await (await page.request.get(`${api}/api/status`)).json()).active_benchmark) break
    await page.waitForTimeout(1000)
  }
  await page.waitForTimeout(2500)
}
if ((await (await page.request.get(`${api}/api/status`)).json()).active_benchmark) fail('a benchmark is already running on the server')
await page.goto(`${base}/gpu-lab`, { waitUntil: 'networkidle' })
const sec = page.locator('section[aria-labelledby="showcase"]')
const lane = (title) => sec.getByRole('heading', { name: title, exact: true }).locator('xpath=ancestor::div[contains(@class,"card")][1]')
const laneText = async (title) => (await lane(title).innerText()).replace(/\s+/g, ' ').trim()
const offered = (await sec.getByRole('radiogroup', { name: 'Batch size for the showcase' }).getByRole('radio').allTextContents()).map((t) => t.trim())
log('batch sizes: ' + offered.join(' / '))
if (offered.join(',') !== '1,2,4,8,16,32,64,128') fail('the showcase should offer batch sizes 1 … 128')
const picked = (await sec.getByRole('radiogroup', { name: 'Batch size for the showcase' }).getByRole('radio', { checked: true }).textContent()).trim()
if (picked !== '32') fail(`the showcase should open at batch 32, saw ${picked}`)
if (!(await sec.getByText('32 images go through the AI together').count())) fail('the batch picture should describe 32 images')
if ((await page.getByText('Image-preparation kernel: threads per block').count()) !== 0) fail('the threads-per-block card should be gone')
if ((await page.getByRole('button', { name: 'Run benchmark' }).count()) !== 0) fail('the experiment form should be gone')
const opts = sec.getByRole('group', { name: 'Optimizations for the enhanced GPU' })
if (!(await opts.getByRole('button').first().isDisabled())) fail('optimizations must wait for the CPU vs GPU baselines')
await sec.getByRole('button', { name: 'Run CPU vs GPU' }).click()
await idle()
const gpu = await laneText('Basic GPU')
log('baselines: ' + gpu)
if (!/faster than the CPU/.test(gpu)) fail('the basic GPU lane should compare itself with the CPU')
// Every run grades its own random images; the CPU and basic GPU share one run, so they graded the same ones.
const imagesOf = async (title) => lane(title).getByText(/randomly picked retina images/).getAttribute('title')
const baseImages = await imagesOf('Basic GPU')
if (!/^IDRiD_\d+ \((train|val|test)\)(, IDRiD_\d+ \((train|val|test)\))*$/.test(baseImages ?? '')) fail(`unexpected image list: ${baseImages}`)
if ((await imagesOf('CPU')) !== baseImages) fail('the CPU and basic GPU lanes ran in one run and should list the same images')
log(`baseline images: ${baseImages.split(', ').length} (${baseImages.split(', ').slice(0, 3).join(', ')} …)`)
// The drawn retinas are dealt into the lane as thumbnails that really load.
const thumbs = lane('Basic GPU').locator('img[src^="/api/library/"]')
await page.waitForFunction((n) => [...document.querySelectorAll('img[src^="/api/library/"]')].filter((i) => i.complete && i.naturalWidth > 0).length >= n, 5)
log(`thumbnails in the basic GPU lane: ${await thumbs.count()}`)
if ((await thumbs.count()) < 1) fail('the lane should show thumbnails of its random images')
// The explainer follows the pointer.
await opts.getByRole('button', { name: /Folded layers/ }).hover()
await sec.getByText('normalization', { exact: true }).waitFor()
if (!/What Folded layers does/.test(await sec.getByText(/^What .* does$/).innerText())) fail('the explainer should show the optimization pointed at')
await page.mouse.move(0, 0)
// Selecting an optimization does not measure anything until Run is pressed.
const runEnhanced = sec.getByRole('button', { name: /^(Run enhanced GPU|Run again)$/ })
if (!(await runEnhanced.isDisabled())) fail('Run enhanced GPU needs at least one optimization selected')
const names = ['16-bit numbers', 'Merged steps', 'Folded layers', 'Cache-sized groups', 'Recorded replay']
if ((await opts.getByRole('button').count()) !== names.length) fail('the showcase should offer five optimizations')
for (const name of names) {
  const chip = opts.getByRole('button', { name: new RegExp(name) })
  if (!/next/.test(await chip.innerText())) fail(`${name} should be marked as the next optimization`)
  await chip.click()
  await page.waitForTimeout(800)
  if ((await (await page.request.get(`${api}/api/status`)).json()).active_benchmark) fail('selecting an optimization must not start a run')
  await runEnhanced.click()
  await idle()
  log(`+ ${name}: ` + await laneText('Enhanced GPU'))
  const badge = await lane('Enhanced GPU').getByRole('status').allInnerTexts()
  if (!badge.some((t) => /faster than the last step/.test(t))) fail(`a faster step should burst with its gain (${name}: ${badge.join(' | ')})`)
  if (name === 'Cache-sized groups' && !/\d images? at a time/.test(await laneText('Enhanced GPU'))) fail('the groups step should say how many images run at a time')
  if (name === 'Cache-sized groups' && !(await sec.getByText(/through the AI together, \w+ at a time in cache-sized groups/).count())) fail('the batch picture should regroup')
}
if (!/All five optimizations/.test(await laneText('Enhanced GPU'))) fail('all five optimizations together should be named as such')
if ((await imagesOf('Enhanced GPU')) === baseImages) fail('a new run should draw a new random set of images')
if (!/Peak GPU memory: [\d.]+ (GB|MB)/.test(await laneText('Enhanced GPU'))) fail('the enhanced lane should show its peak GPU memory')
if (!/Peak memory: not tracked on the CPU/.test(await laneText('CPU'))) fail('the CPU lane should say its memory is not tracked')
const memRows = await page.getByRole('heading', { name: 'GPU memory used' }).locator('xpath=ancestor::div[contains(@class,"card")][1]').locator('li').count()
log(`memory chart rows: ${memRows}`)
if (memRows !== 6) fail(`the memory chart should show the basic GPU and five steps, saw ${memRows}`)
const journey = await page.getByRole('img', { name: /Speed-up over the CPU/ }).getAttribute('aria-label')
log('journey: ' + journey)
if ((journey.match(/×/g) ?? []).length !== 7) fail('the journey should show CPU, GPU and five optimization steps')
// Each step is faster than the one before it, beyond the noise rule.
const speedups = [...journey.matchAll(/([\d,.]+)×/g)].map((m) => Number(m[1].replace(/,/g, '')))
if (speedups.some((v, i) => i > 0 && !(v > speedups[i - 1]))) fail(`every step should be faster than the last: ${speedups.join(' → ')}`)
const journeyCard = page.getByRole('heading', { name: 'The speed-up journey' }).locator('xpath=ancestor::div[contains(@class,"card")][1]')
const withinNoise = await journeyCard.getByText('≈ within noise', { exact: true }).count()
log(`steps within noise: ${withinNoise}`)
if (withinNoise) fail('every optimization step should be a measurable gain at batch 32')
await journeyCard.scrollIntoViewIfNeeded()
await page.waitForTimeout(1500)
await journeyCard.screenshot({ path: `${out}/showcase-journey.png` })
await page.getByRole('heading', { name: 'GPU memory used' }).locator('xpath=ancestor::div[contains(@class,"card")][1]').screenshot({ path: `${out}/showcase-memory.png` })
await opts.locator('xpath=ancestor::div[contains(@class,"card")][1]').screenshot({ path: `${out}/showcase-options.png` })
await sec.getByRole('heading', { name: 'Enhanced GPU', exact: true }).locator('xpath=ancestor::div[contains(@class,"grid")][1]').screenshot({ path: `${out}/showcase-lanes.png` })
if (!(await page.getByText('Results by mode and batch size').count())) fail('measured performance should show the session results')
// The race length is a toggle (5–20 s); race for 10 seconds.
const raceLength = sec.getByRole('radiogroup', { name: 'Race length' })
if ((await raceLength.getByRole('radio').allTextContents()).map((t) => t.trim()).join(',') !== '5 s,10 s,15 s,20 s') fail('the race should offer 5, 10, 15 and 20 s')
await raceLength.getByRole('radio', { name: '10 s', exact: true }).click()
if (!(await sec.getByRole('heading', { name: 'Race them for 10 real seconds' }).count())) fail('the race title should follow the chosen length')
await sec.getByRole('button', { name: 'Race for 10 seconds' }).click()
if (!(await raceLength.getByRole('radio', { name: '20 s', exact: true }).isDisabled())) fail('the race length should be locked while racing')
await sec.getByRole('button', { name: 'Race again' }).waitFor({ timeout: 20000 })
log('race: ' + (await sec.getByText(/^In 10 seconds:/).textContent()).trim())
// Reduced motion: everything still renders (still drawings, a still gain badge), without errors.
await page.emulateMedia({ reducedMotion: 'reduce' })
await sec.getByRole('heading', { name: 'Enhanced GPU', exact: true }).scrollIntoViewIfNeeded()
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/showcase-reduced.png` })
log('reduced motion: ' + (await sec.getByText(/^What .* does$/).innerText()))
if (errors.length) { console.log('ERRORS:\n' + errors.join('\n')); process.exitCode = 1 }
await browser.close()
