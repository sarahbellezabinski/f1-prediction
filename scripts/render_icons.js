// Render the app's home-screen icons (the mini race car on charcoal) to docs/icons/.
// usage: node scripts/render_icons.js   (Playwright + Chromium)
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = path.join(__dirname, '..', 'docs', 'icons');

const kart = `<symbol id="kart" viewBox="0 0 64 26">
  <ellipse cx="33" cy="24.6" rx="27" ry="1.4" fill="#000" opacity=".35"/>
  <rect x="2.5" y="5" width="3" height="11" rx="1.5" fill="#2E2628"/>
  <rect x="1" y="3.5" width="10" height="3.4" rx="1.7" fill="#A52D39"/>
  <path d="M6 16.5C6 13 9.5 11.6 15 11.6H29.5C31.5 8.2 37.5 7.6 40.5 10.6L50 12.6C56 13.8 60.5 15 61.5 17.4V18.6C61.5 19.9 60.6 20.6 59.4 20.6H8.6C6.9 20.6 6 19.4 6 17.4Z" fill="#A52D39"/>
  <path d="M13 14.6H51" stroke="#FAF7F2" stroke-width="1.3" stroke-linecap="round" opacity=".85"/>
  <path d="M31 11.2C33 8.6 38 8.3 40 10.8" fill="none" stroke="#2E2628" stroke-width="1.4" stroke-linecap="round"/>
  <circle cx="35.4" cy="9.4" r="3.1" fill="#F1DCE0"/>
  <path d="M35.6 8.6H38.2" stroke="#2E2628" stroke-width="1.3" stroke-linecap="round"/>
  <rect x="53.5" y="19" width="10" height="2.8" rx="1.4" fill="#2E2628"/>
  <circle cx="16" cy="20.2" r="5.3" fill="#2E2628"/><circle cx="16" cy="20.2" r="2.1" fill="#F1DCE0"/>
  <circle cx="49.5" cy="20.6" r="4.6" fill="#2E2628"/><circle cx="49.5" cy="20.6" r="1.8" fill="#F1DCE0"/>
</symbol>`;

function icon(size, pad, rounded) {
  // pad = share of the icon left empty around the car (maskable icons need more)
  const w = size * (1 - 2 * pad), h = w * 26 / 64, x = (size - w) / 2, y = (size - h) / 2 + size * 0.02;
  const r = rounded ? size * 0.22 : 0;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}"><defs>${kart}</defs>
    <rect width="${size}" height="${size}" rx="${r}" fill="#151112"/>
    <rect x="${size * 0.18}" y="${y + h + size * 0.035}" width="${size * 0.64}" height="${size * 0.012}" rx="${size * 0.006}" fill="#3A3133"/>
    <rect x="${size * 0.18}" y="${y + h + size * 0.06}" width="${size * 0.64}" height="${size * 0.012}" rx="${size * 0.006}" fill="#A52D39" opacity=".8"/>
    <use href="#kart" x="${x}" y="${y}" width="${w}" height="${h}"/></svg>`;
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage();
  for (const [name, size, pad, rounded] of [
    ['icon-192.png', 192, 0.12, false], ['icon-512.png', 512, 0.12, false],
    ['icon-maskable-512.png', 512, 0.2, false], ['apple-touch-icon.png', 180, 0.12, false]]) {
    await p.setViewportSize({ width: size, height: size });
    await p.setContent(`<html><body style="margin:0;background:#151112">${icon(size, pad, rounded)}</body></html>`);
    await p.screenshot({ path: path.join(OUT, name), clip: { x: 0, y: 0, width: size, height: size } });
  }
  await b.close();
  console.log('icons written to', OUT);
})();
