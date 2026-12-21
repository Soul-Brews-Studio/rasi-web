// same-signs.js: read every sample under the three paths and compare the sign tables (planets by sign) they print
const BASE = "https://soul-brews-studio.github.io/rasi-web/";
const task = await useTaskSpace("rasi-web book captures");
const page = task.page("p1");
const samples = ["คนตัวอย่าง", "ผังลายมือจากตำรา", "ผังนวางศ์", "หน้าที่มี 3 ผัง"];
const got = {};
for (const flag of ["", "?ep=wasm", "?fp32"]) {
  await page.goto(BASE + flag);
  for (const s of samples) {
    await page.evaluate(() => { document.querySelector('#status').textContent = ''; });
    await page.click(`text=${s}`);
    await page.waitForFunction(() => / ms · /.test(document.querySelector('#status').textContent), undefined, {timeout: 180000});
    const t = await page.evaluate(() => [...document.querySelectorAll('.chart')].map(c =>
      [...c.querySelector('table').rows].slice(1).map(r => r.cells[0].textContent + ':' + r.cells[1].textContent.split(' · ').map(x => x[0]).join('')).join(' ')));
    (got[s] ||= []).push(t.join(' | '));
  }
}
for (const s of samples) {
  const same = got[s].every(x => x === got[s][0]);
  console.log(`${s}: ${same ? 'same on webgpu-fp16, wasm-fp16, webgpu-fp32' : 'DIFFERENT'}`);
  console.log('  ' + got[s][0]);
}
