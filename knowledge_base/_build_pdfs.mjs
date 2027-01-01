/**
 * Standalone A4 PDF builder for Kandinsky3D-geo knowledge_base/ using Node 24 built-in
 * WebSocket + Chrome DevTools Protocol (CDP). Zero external npm dependencies, CPU only.
 * Keeps TEMP/TMP/TMPDIR and Chrome userDataDir strictly inside M:\Neyrosety\Kandinsky3D-geo\.tmp.
 *
 * Usage:
 *   node knowledge_base/_build_pdfs.mjs
 *   node knowledge_base/_build_pdfs.mjs catalog 01_geometry_sculpt_and_redecode
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const kbRoot = path.dirname(fileURLToPath(import.meta.url));
const workspaceRoot = path.resolve(kbRoot, '..');
const pdfSrcDir = path.join(kbRoot, '_pdf_src');
const tempRoot = path.join(workspaceRoot, '.tmp');
const profileDir = path.join(tempRoot, 'chrome_kb_pdf');

process.env.TEMP = process.env.TMP = process.env.TMPDIR = tempRoot;
fs.mkdirSync(profileDir, { recursive: true });

function findBrowser() {
  const candidates = [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Headless Chrome/Edge executable not found.');
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

function httpGetJson(url, timeoutMs = 2000) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      let raw = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { raw += chunk; });
      res.on('end', () => {
        if (res.statusCode !== 200) {
          reject(new Error(`HTTP ${res.statusCode} for ${url}`));
          return;
        }
        try {
          resolve(JSON.parse(raw));
        } catch (err) {
          reject(err);
        }
      });
    });
    req.on('error', reject);
    req.on('timeout', () => req.destroy(new Error(`Timeout for ${url}`)));
  });
}

function httpPutJson(url, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const req = http.request(url, { method: 'PUT', timeout: timeoutMs }, (res) => {
      let raw = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { raw += chunk; });
      res.on('end', () => {
        if (res.statusCode !== 200) {
          reject(new Error(`HTTP ${res.statusCode} for ${url}`));
          return;
        }
        try {
          resolve(JSON.parse(raw));
        } catch (err) {
          reject(err);
        }
      });
    });
    req.on('error', reject);
    req.on('timeout', () => req.destroy(new Error(`Timeout for ${url}`)));
    req.end();
  });
}

async function waitForCdp(port, deadlineMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < deadlineMs) {
    try {
      return await httpGetJson(`http://127.0.0.1:${port}/json/version`, 1500);
    } catch {
      await new Promise((r) => setTimeout(r, 200));
    }
  }
  throw new Error(`Timed out waiting for Chrome CDP on port ${port}`);
}

class CdpSession {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', (ev) => reject(ev.error || new Error('WebSocket error')), { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (typeof msg.id === 'number') {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.error) {
          entry.reject(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
        } else {
          entry.resolve(msg.result || {});
        }
      } else if (msg.method) {
        const list = this.listeners.get(msg.method);
        if (list) {
          for (const cb of [...list]) cb(msg.params || {});
        }
      }
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  once(method, timeoutMs = 60000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        off();
        reject(new Error(`Timed out waiting for CDP event ${method}`));
      }, timeoutMs);
      const handler = (params) => {
        clearTimeout(timer);
        off();
        resolve(params);
      };
      const off = () => {
        const arr = this.listeners.get(method) || [];
        const idx = arr.indexOf(handler);
        if (idx >= 0) arr.splice(idx, 1);
      };
      const arr = this.listeners.get(method) || [];
      arr.push(handler);
      this.listeners.set(method, arr);
    });
  }

  close() {
    try { this.ws.close(); } catch { /* ignore */ }
  }
}

const TARGET_MAP = {
  catalog: {
    html: path.join(pdfSrcDir, 'catalog.html'),
    pdf: path.join(kbRoot, '00_Knowledge_Base_Guide_RU.pdf'),
    label: 'Kandinsky3D Studio v4.0 · База знаний (knowledge_base)',
  },
};

if (fs.existsSync(pdfSrcDir)) {
  for (const name of fs.readdirSync(pdfSrcDir).sort()) {
    if (!name.endsWith('.html') || name === 'catalog.html') continue;
    const slug = name.replace(/\.html$/i, '');
    const skillDir = path.join(kbRoot, slug);
    if (fs.existsSync(skillDir)) {
      TARGET_MAP[slug] = {
        html: path.join(pdfSrcDir, name),
        pdf: path.join(skillDir, 'README_RU.pdf'),
        label: `Kandinsky3D Studio v4.0 · Скилл ${slug}`,
      };
    }
  }
}

const cliArgs = process.argv.slice(2).filter(Boolean);
const selectedKeys = cliArgs.length ? cliArgs : Object.keys(TARGET_MAP);

const browserPath = findBrowser();
const port = await getFreePort();
const chromeProc = spawn(
  browserPath,
  [
    '--headless=new',
    `--remote-debugging-port=${port}`,
    '--remote-allow-origins=*',
    `--user-data-dir=${profileDir}`,
    '--no-sandbox',
    '--no-proxy-server',
    '--disable-extensions',
    '--disable-background-networking',
    '--disable-sync',
    '--no-first-run',
    '--disable-gpu',
    '--disable-gpu-compositing',
    'about:blank',
  ],
  {
    stdio: 'ignore',
    env: { ...process.env, TEMP: tempRoot, TMP: tempRoot, TMPDIR: tempRoot },
  }
);

try {
  await waitForCdp(port);
  for (const key of selectedKeys) {
    const job = TARGET_MAP[key];
    if (!job || !fs.existsSync(job.html)) {
      throw new Error(`Missing PDF target: ${key}`);
    }
    const target = await httpPutJson(`http://127.0.0.1:${port}/json/new?about:blank`);
    const cdp = new CdpSession(target.webSocketDebuggerUrl);
    await cdp.ready;
    const pageErrors = [];
    const onExc = (params) => {
      const desc = params?.exceptionDetails?.exception?.description || params?.exceptionDetails?.text || 'Unknown JS error';
      pageErrors.push(desc);
    };
    const excList = cdp.listeners.get('Runtime.exceptionThrown') || [];
    excList.push(onExc);
    cdp.listeners.set('Runtime.exceptionThrown', excList);

    try {
      await cdp.send('Page.enable');
      await cdp.send('Runtime.enable');
      const loadDone = cdp.once('Page.loadEventFired', 60000);
      await cdp.send('Page.navigate', { url: pathToFileURL(job.html).href });
      await loadDone;

      const check = await cdp.send('Runtime.evaluate', {
        awaitPromise: true,
        returnByValue: true,
        expression: `(async () => {
          if (document.fonts && document.fonts.ready) await document.fonts.ready;
          const imgs = Array.from(document.querySelectorAll('img'));
          const broken = [];
          for (const img of imgs) {
            if (!img.complete) {
              await new Promise((res) => { img.onload = res; img.onerror = res; });
            }
            if (img.naturalWidth === 0) broken.push(img.getAttribute('src'));
          }
          return { count: imgs.length, broken };
        })()`,
      });

      const val = check?.result?.value || { count: 0, broken: [] };
      if (val.broken && val.broken.length > 0) {
        throw new Error(`Broken image(s) in ${job.html}: ${val.broken.join(', ')}`);
      }
      if (pageErrors.length > 0) {
        throw new Error(`JS error(s) in ${job.html}: ${pageErrors.join('; ')}`);
      }

      const headerTemplate = `<div style="width:100%;font-family:'Segoe UI',Arial,sans-serif;font-size:7.5px;color:#64748b;padding:0 12mm;display:flex;justify-content:space-between;"><span>${job.label}</span><span>M:\\Neyrosety\\Kandinsky3D-geo\\knowledge_base</span></div>`;
      const footerTemplate = `<div style="width:100%;font-family:'Segoe UI',Arial,sans-serif;font-size:7.5px;color:#64748b;padding:0 12mm;display:flex;justify-content:space-between;"><span>Для людей и AI-агентов Kandinsky3D Studio</span><span>Стр. <span class="pageNumber"></span> из <span class="totalPages"></span></span></div>`;

      const pdfRes = await cdp.send('Page.printToPDF', {
        printBackground: true,
        preferCSSPageSize: false,
        paperWidth: 8.27,
        paperHeight: 11.69,
        marginTop: 0.55,
        marginBottom: 0.58,
        marginLeft: 0.48,
        marginRight: 0.48,
        displayHeaderFooter: true,
        headerTemplate,
        footerTemplate,
      });

      const buf = Buffer.from(pdfRes.data, 'base64');
      if (buf.subarray(0, 5).toString('ascii') !== '%PDF-') {
        throw new Error(`Output for ${key} is not a valid PDF`);
      }
      fs.writeFileSync(job.pdf, buf);
      console.log(`BUILT_PDF: ${job.pdf} (${buf.length} bytes, images=${val.count})`);
    } finally {
      cdp.close();
      try { await httpGetJson(`http://127.0.0.1:${port}/json/close/${target.id}`, 2000); } catch { /* ignore */ }
    }
  }
} finally {
  try { chromeProc.kill(); } catch { /* ignore */ }
}
