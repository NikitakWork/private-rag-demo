// Browser check of the page with Playwright (Chromium). Needs a running server and Ollama:
//   python -m rag serve --port 8010 &
//   BASE_URL=http://127.0.0.1:8010 node scripts/ui_check.js [screenshot-dir]
// Checks: drag-and-drop upload (synthetic DataTransfer events, not an OS-level drag), a click on a [n] marker,
// the refusal stamp, and that a hostile file name is shown as text. Exits non-zero if a check fails.
const { chromium } = require('playwright');

const BASE = process.env.BASE_URL || 'http://127.0.0.1:8010';
const SHOTS = process.argv[2];
const results = [];
const STAMP = Date.now();
const NAME = `ui-check-parking-${STAMP}.md`;
const BODY = `# Parking\n\n## Bicycles\n\nBicycles may be parked in the yard behind the office, free of charge. (run ${STAMP})\n`;
const check = (name, ok, detail = '') => { results.push({ name, ok, detail }); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  -- ' + detail : ''}`); };

async function dropFile(page, name, content, type = 'text/markdown') {
  await page.evaluate(({ name, content, type }) => {
    const dt = new DataTransfer();
    dt.items.add(new File([content], name, { type }));
    const target = document.querySelector('#drop');
    for (const t of ['dragenter', 'dragover']) target.dispatchEvent(new DragEvent(t, { dataTransfer: dt, bubbles: true, cancelable: true }));
    window.__overClass = target.classList.contains('over');
    target.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  }, { name, content, type });
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  page.on('dialog', async d => { errors.push('dialog: ' + d.message()); await d.dismiss(); });
  await page.goto(BASE);
  await page.waitForFunction(() => document.querySelectorAll('#docs .doc').length > 0);
  const before = await page.locator('#docs .doc').count();

  // 1. drag and drop
  await dropFile(page, NAME, BODY);
  await page.waitForFunction(() => /passages indexed/.test(document.querySelector('#msg-upload').textContent), null, { timeout: 15000 });
  check('drop: drag-over highlight is set during the drag', await page.evaluate(() => window.__overClass));
  check('drop: highlight is removed after the drop', !(await page.locator('#drop').getAttribute('class') || '').includes('over'));
  check('drop: message says the file was indexed', new RegExp(NAME.replace(/\./g, '\\.') + ': 1 passages indexed').test(await page.locator('#msg-upload').textContent()),
        await page.locator('#msg-upload').textContent());
  await page.waitForFunction(n => document.querySelectorAll('#docs .doc').length === n + 1, before);
  check('drop: file appears in the library list', (await page.locator('#docs .nm', { hasText: NAME }).count()) === 1);
  await dropFile(page, NAME, BODY);
  await page.waitForFunction(() => /already in the library/.test(document.querySelector('#msg-upload').textContent), null, { timeout: 15000 });
  check('drop: the same file again is reported as a duplicate', true);
  await dropFile(page, 'bad.exe', 'MZ', 'application/octet-stream');
  await page.waitForFunction(() => document.querySelector('#msg-upload').classList.contains('bad'), null, { timeout: 15000 });
  check('drop: unsupported type shows an error', /unsupported file type/.test(await page.locator('#msg-upload').textContent()), await page.locator('#msg-upload').textContent());

  // 2. a hostile file name is data, not markup
  await dropFile(page, '<img src=x onerror="window.__xss=1">.md', `# X\n\nsome harmless sentence about pineapples and hats ${STAMP}\n`);
  await page.waitForFunction(() => /passages indexed/.test(document.querySelector('#msg-upload').textContent), null, { timeout: 15000 });
  await page.waitForTimeout(500);
  check('name: no script ran and no <img> was created from the name', !(await page.evaluate(() => window.__xss)) && (await page.locator('#docs img').count()) === 0 && errors.length === 0, errors.join('; '));
  check('name: the name is shown literally', (await page.locator('#docs .nm', { hasText: '<img src=x' }).count()) === 1);

  // 3. ask, then click a [n] marker
  await page.fill('#q', 'Where can I park my bicycle?');
  await page.press('#q', 'Enter');
  await page.waitForSelector('.turn .cols .cite', { timeout: 180000 });
  await page.waitForFunction(() => !document.querySelector('.txt.cur'), null, { timeout: 180000 });
  const answer = await page.locator('.turn .txt').first().innerText();
  const cards = await page.locator('.turn .src').count();
  check('answer: has at least one [n] marker and source cards', (await page.locator('.turn .txt .cite').count()) > 0 && cards > 0, `answer="${answer.replace(/\s+/g, ' ')}" cards=${cards}`);
  const cite = page.locator('.turn .txt .cite').first();
  const n = Number(await cite.textContent());
  const card = page.locator('.turn .src').nth(n - 1);
  const openBefore = (await card.getAttribute('class')).includes('open');
  await cite.click();
  const cls = await card.getAttribute('class');
  check(`click [${n}]: source card ${n} gets the "open" and "flash" classes`, /\bopen\b/.test(cls) && /\bflash\b/.test(cls), `before open=${openBefore}, after class="${cls}"`);
  check(`click [${n}]: the card is the one for ${n} and shows the cited file`, (await card.innerText()).includes(NAME), (await card.innerText()).replace(/\s+/g, ' ').slice(0, 120));
  const others = await page.locator('.turn .src.flash').count();
  check('click: only that one card is highlighted', others === 1, `flashing cards=${others}`);
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/ui-cite-click.png` });

  // 3b. several cards: the real server and model, then a stubbed /api/ask so that a marker other than [1] is clicked
  await page.fill('#q', 'How many days of annual leave do I get?');
  await page.press('#q', 'Enter');
  await page.waitForFunction(() => document.querySelectorAll('.turn').length === 2 && !document.querySelector('.txt.cur'), null, { timeout: 180000 });
  const t2 = page.locator('.turn').last();
  const nCards = await t2.locator('.src').count();
  await t2.locator('.txt .cite').first().click();
  check('click with several cards: exactly one of them is highlighted', nCards > 1 && (await t2.locator('.src.flash').count()) === 1, `cards=${nCards}`);

  const sse = (ev, d) => `event: ${ev}\ndata: ${JSON.stringify(d)}\n\n`;
  const srcs = [1, 2, 3, 4].map(n => ({ n, doc: `doc${n}.md`, section: `Section ${n}`, page: null, text: `Passage number ${n}.`, matched: [] }));
  await page.route('**/api/ask', route => route.fulfill({ status: 200, contentType: 'text/event-stream', body:
    sse('sources', { mode: 'bm25', sources: srcs }) + sse('token', { text: 'First fact [1]. Second fact [3].' }) +
    sse('done', { abstained: false, reason: '', cited: [1, 3], invalid_citations: [], refused: false, uncited: false }) }));
  await page.fill('#q', 'stubbed question');
  await page.press('#q', 'Enter');
  await page.waitForFunction(() => document.querySelectorAll('.turn').length === 3 && !document.querySelector('.txt.cur'), null, { timeout: 15000 });
  const t3 = page.locator('.turn').last();
  await t3.locator('.txt .cite', { hasText: '3' }).click();
  const flashing = await t3.locator('.src.flash').evaluateAll(els => els.map(e => e.querySelector('.n').textContent));
  check('stubbed SSE, click [3]: card 3 (and only card 3) is highlighted', flashing.length === 1 && flashing[0] === '3', `flashing=${flashing}`);
  check('stubbed SSE: cited cards are marked, the others dimmed', (await t3.locator('.src.cited').count()) === 2 && (await t3.locator('.src.dim').count()) === 2);
  await page.unroute('**/api/ask');

  // 4. refusal
  await page.fill('#q', 'What is the stock option vesting schedule?');
  await page.press('#q', 'Enter');
  await page.waitForSelector('.stamp', { timeout: 180000 });
  const turn = page.locator('.turn').last();
  check('refusal: the "Not in the documents" stamp is shown', /Not in the documents/.test(await turn.locator('.stamp').innerText()));
  check('refusal: the refusal sentence is shown', /can't find this in the provided documents/i.test(await turn.locator('.txt').innerText()));
  check('refusal: passages are marked as not used', /not used for an answer/.test(await turn.locator('h3').innerText()) && (await turn.locator('.src.dim').count()) === (await turn.locator('.src').count()));
  check('refusal: the reason line is shown', (await turn.locator('.reason').count()) === 1, await turn.locator('.reason').first().innerText().catch(() => ''));
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/ui-refusal.png` });

  check('no page errors or dialogs during the run', errors.length === 0, errors.join('; '));
  await browser.close();
  process.exit(results.every(r => r.ok) ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
