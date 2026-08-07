// node cdp.mjs <url>  — drives window.probe(20) in headless Chrome over CDP.
// No puppeteer, no npm install: Node 18+ has a global WebSocket.
const [, , url] = process.argv;
const targets = await (await fetch('http://localhost:9224/json')).json();
const page = targets.find((t) => t.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
const logs = [];
ws.addEventListener('message', (e) => {
  const m = JSON.parse(e.data);
  if (m.method === 'Runtime.consoleAPICalled') {
    logs.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
  }
  if (m.method === 'Runtime.exceptionThrown') {
    logs.push('EXCEPTION: ' + JSON.stringify(m.params.exceptionDetails?.exception?.description ?? m.params));
  }
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
});
const send = (method, params = {}) =>
  new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
await new Promise((r) => ws.addEventListener('open', r));
await send('Runtime.enable');
await send('Page.enable');
await send('Page.navigate', { url });
for (let i = 0; i < 120; i++) {
  const r = await send('Runtime.evaluate', { expression: 'document.readyState', returnByValue: true });
  if (r.result?.result?.value === 'complete') break;
  await new Promise((r) => setTimeout(r, 500));
}
// Wait for the module to finish evaluating and define window.roundTrip.
for (let i = 0; i < 60; i++) {
  const r = await send('Runtime.evaluate', { expression: 'typeof window.probe', returnByValue: true });
  if (r.result?.result?.value === 'function') break;
  await new Promise((r) => setTimeout(r, 500));
}
const r = await send('Runtime.evaluate', {
  expression: 'window.probe(20)',
  awaitPromise: true, returnByValue: true, timeout: 600000,
});
const val = r.result?.result?.value;
console.log(JSON.stringify({
  result: val ?? null,
  error: r.result?.exceptionDetails?.exception?.description ?? null,
  console: logs,
}, null, 2));
process.exit(0);
