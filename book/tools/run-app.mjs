// run-app.mjs: load the real app.js and astronomy-engine in a Node vm with browser stubs,
// then call the same functions the page calls (no copy of the code).
import fs from 'node:fs'; import vm from 'node:vm';
const ctx = {console, URL, URLSearchParams, Math, Date, Object, Array, Number, String, Float32Array, Uint8Array,
  location: {href: 'https://soul-brews-studio.github.io/rasi-web/', search: ''}, navigator: {},
  ort: {env: {wasm: {}}}};
ctx.window = ctx; ctx.self = ctx; vm.createContext(ctx);
vm.runInContext(fs.readFileSync('vendor/astronomy.browser.min.js', 'utf8'), ctx);
vm.runInContext(fs.readFileSync('app.js', 'utf8'), ctx);
const {sector, positions} = ctx.rasi;
const what = process.argv[2];
if (what === 'sector') {
  const SIGNS = ['เมษ','พฤษภ','เมถุน','กรกฎ','สิงห์','กันย์','ตุลย์','พิจิก','ธนู','มังกร','กุมภ์','มีน'];
  for (const [dx, dy] of [[0,-100],[-60,-100],[-100,-60],[-100,0],[-100,60],[-60,100],[0,100],[60,100],[100,60],[100,0],[100,-60],[60,-100],[10,10]]) {
    const s = sector(dx, dy, 40);
    console.log(`dx=${String(dx).padStart(4)} dy=${String(dy).padStart(4)} -> ${s < 0 ? 'ช่องกลาง' : `${s} ${SIGNS[s]}`}`);
  }
} else {
  const when = process.argv[3] || '2000-01-01 12:00';
  const NAME = {'๑':'อาทิตย์','๒':'จันทร์','๓':'อังคาร','๔':'พุธ','๕':'พฤหัสบดี','๖':'ศุกร์','๗':'เสาร์','๘':'ราหู','๙':'เกตุ','๐':'มฤตยู','ล':'ลัคนา'};
  const P = positions(when);
  console.log(when, 'Bangkok, sidereal Lahiri');
  for (const [g, lon] of Object.entries(P)) console.log(`${g} ${NAME[g].padEnd(9)} ${lon.toFixed(3).padStart(8)}°  sign ${Math.floor(lon / 30)}`);
}
