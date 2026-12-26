// Optional Windows end-to-end check with a clean profile and an isolated DB.
const { chromium } = require('playwright');
const { spawn, execFileSync } = require('node:child_process');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const { once } = require('node:events');
const python = process.env.PYTHON || '.venv/python.exe';
const origin = 'http://127.0.0.1:7871/';
fs.mkdirSync('local', {recursive:true});
const env = {...process.env, PROMPTCRAFT_LOCAL:fs.mkdtempSync('local/qa-'),
  PYTHONUTF8:'1', CUDA_VISIBLE_DEVICES:'-1'};
const server = spawn(python,['tests/offline.py'], {windowsHide:true,env});
const errors = [];
async function exercise() {
  await new Promise((resolve,reject)=>{
    server.stderr.on('data',d=>{
      if(String(d).includes('External connection blocked')) errors.push(String(d));
      if(String(d).includes('Uvicorn running')) resolve();
      process.stderr.write(d);
    });
    server.on('error',reject);
    server.on('exit',()=>reject(Error('server exited')));
  });
  const browser = await chromium.launch({channel:'chrome',headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1360,height:900},
      permissions:['clipboard-read','clipboard-write']});
    page.on('pageerror',e=>errors.push(e.message));
    page.setDefaultTimeout(8000);
    await page.route('**/*',r=>{
      if (!r.request().url().startsWith(origin)) {
        errors.push(r.request().url());
        return r.abort();
      }
      return r.continue();
    });
    await page.goto(origin);
    await require('./browser.cjs')(page);
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
}
(async()=>{
  try { await exercise(); }
  finally {
    if(server.kill()) await once(server,'exit');
  }
  execFileSync(python,['tests/offline.py','verify'],{env,stdio:'inherit',windowsHide:true});
})().catch(e=>{console.error(e);process.exitCode=1});
