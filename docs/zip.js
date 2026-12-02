/* Shared download engine: repository listing, raw file fetch, streaming zip (STORE + zip64) to disk or a Blob. */
const OWNER = 'Jiyath5516F', REPO = 'The-Photo-Realistic-Project', BRANCH = 'main';
const RES = ['4K', '2K', '1K', '512', '256'];
const RES_PX = { '4K': 4096, '2K': 2048, '1K': 1024, '512': 512, '256': 256 };
const FORCE_BLOB = new URLSearchParams(location.search).has('blob');
const fmt = b => b >= 1073741824 ? (b / 1073741824).toFixed(2) + ' GB' : b >= 1048576 ? (b / 1048576).toFixed(b >= 1048576 * 100 ? 0 : 1) + ' MB' : Math.max(1, Math.round(b / 1024)) + ' KB';
// ---------- CRC-32 (zip)
const CRC_TABLE = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(u8) { let c = 0xFFFFFFFF; for (let i = 0; i < u8.length; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xFF] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }

// ---------- streaming STORE zip writer with zip64 (offsets and totals above 4 GB)
class ZipWriter {
  constructor(sink) { this.sink = sink; this.offset = 0; this.entries = []; this.enc = new TextEncoder(); }
  async write(u8) { await this.sink.write(u8); this.offset += u8.length; }
  async add(name, data) {
    const nameB = this.enc.encode(name), crc = crc32(data), d = new Date();
    const dosTime = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
    const dosDate = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); h.setUint16(8, 0, true);
    h.setUint16(10, dosTime, true); h.setUint16(12, dosDate, true); h.setUint32(14, crc, true);
    h.setUint32(18, data.length, true); h.setUint32(22, data.length, true); h.setUint16(26, nameB.length, true); h.setUint16(28, 0, true);
    this.entries.push({ nameB, crc, size: data.length, offset: this.offset, dosTime, dosDate });
    await this.write(new Uint8Array(h.buffer)); await this.write(nameB); await this.write(data);
  }
  async finish() {
    const cdStart = this.offset; const BIG = 0xFFFFFFFF;
    for (const e of this.entries) {
      const z64 = e.offset >= BIG; const extraLen = z64 ? 12 : 0;
      const h = new DataView(new ArrayBuffer(46 + extraLen));
      h.setUint32(0, 0x02014b50, true); h.setUint16(4, 45, true); h.setUint16(6, z64 ? 45 : 20, true); h.setUint16(8, 0x0800, true);
      h.setUint16(10, 0, true); h.setUint16(12, e.dosTime, true); h.setUint16(14, e.dosDate, true); h.setUint32(16, e.crc, true);
      h.setUint32(20, e.size, true); h.setUint32(24, e.size, true); h.setUint16(28, e.nameB.length, true); h.setUint16(30, extraLen, true);
      h.setUint16(32, 0, true); h.setUint16(34, 0, true); h.setUint16(36, 0, true); h.setUint32(38, 0, true);
      h.setUint32(42, z64 ? BIG : e.offset, true);
      if (z64) { h.setUint16(46, 0x0001, true); h.setUint16(48, 8, true); h.setBigUint64(50, BigInt(e.offset), true); }
      const head = new Uint8Array(h.buffer);
      await this.write(head.subarray(0, 46)); await this.write(e.nameB); if (z64) await this.write(head.subarray(46));
    }
    const cdSize = this.offset - cdStart, n = this.entries.length;
    const need64 = cdStart >= BIG || cdSize >= BIG || n >= 0xFFFF;
    if (need64) {
      const z = new DataView(new ArrayBuffer(56 + 20)); const zOff = this.offset;
      z.setUint32(0, 0x06064b50, true); z.setBigUint64(4, 44n, true); z.setUint16(12, 45, true); z.setUint16(14, 45, true);
      z.setUint32(16, 0, true); z.setUint32(20, 0, true); z.setBigUint64(24, BigInt(n), true); z.setBigUint64(32, BigInt(n), true);
      z.setBigUint64(40, BigInt(cdSize), true); z.setBigUint64(48, BigInt(cdStart), true);
      z.setUint32(56, 0x07064b50, true); z.setUint32(60, 0, true); z.setBigUint64(64, BigInt(zOff), true); z.setUint32(72, 1, true);
      await this.write(new Uint8Array(z.buffer));
    }
    const e = new DataView(new ArrayBuffer(22));
    e.setUint32(0, 0x06054b50, true); e.setUint16(4, 0, true); e.setUint16(6, 0, true);
    e.setUint16(8, Math.min(n, 0xFFFF), true); e.setUint16(10, Math.min(n, 0xFFFF), true);
    e.setUint32(12, Math.min(cdSize, BIG), true); e.setUint32(16, Math.min(cdStart, BIG), true); e.setUint16(20, 0, true);
    await this.write(new Uint8Array(e.buffer));
    await this.sink.close();
  }
}

// ---------- sinks: straight to disk (Chrome / Edge) or an in-memory Blob
async function diskSink(name) {
  const handle = await window.showSaveFilePicker({ suggestedName: name, types: [{ description: 'Zip archive', accept: { 'application/zip': ['.zip'] } }] });
  const w = await handle.createWritable();
  return { write: u8 => w.write(u8), close: () => w.close(), done: () => {} };
}
function blobSink(name) {
  const parts = [];
  return { write: async u8 => { parts.push(u8); }, close: async () => {}, done: () => {
    const url = URL.createObjectURL(new Blob(parts, { type: 'application/zip' }));
    const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } };
}

// ---------- repository listing
let TREE = null;
async function loadTree() {
  if (TREE) return TREE;
  const r = await fetch(`https://api.github.com/repos/${OWNER}/${REPO}/git/trees/${BRANCH}?recursive=1`);
  if (!r.ok) throw new Error(r.status === 403 ? 'GitHub is rate-limiting this network (60 lookups an hour). Try again in a few minutes.' : `GitHub listing failed (HTTP ${r.status}).`);
  const j = await r.json();
  TREE = j.tree.filter(t => t.type === 'blob'); return TREE;
}
function filesFor(id) { const p = `java/${id}/`; return TREE.filter(t => t.path.startsWith(p)).map(t => ({ path: t.path, name: t.path.slice(p.length), size: t.size })); }
const raw = p => `https://raw.githubusercontent.com/${OWNER}/${REPO}/${BRANCH}/${p.split('/').map(encodeURIComponent).join('/')}`;
async function fetchBytes(path) {
  for (let i = 0; i < 4; i++) {
    try { const r = await fetch(raw(path)); if (!r.ok) throw new Error('HTTP ' + r.status); return new Uint8Array(await r.arrayBuffer()); }
    catch (e) { if (i === 3) throw new Error(`Could not download ${path} (${e.message}).`); await new Promise(s => setTimeout(s, 1500 * (i + 1))); }
  }
}


// Build one zip from [{path, name, size}] with an optional pack.mcmeta override. onProgress(doneBytes, total, i, n).
async function buildZip(files, name, mcmeta, onProgress) {
  let sink;
  try { sink = (!FORCE_BLOB && window.showSaveFilePicker) ? await diskSink(name) : blobSink(name); }   // the picker must open inside the click
  catch (e) { if (e.name === 'AbortError') return null; sink = blobSink(name); }
  const zip = new ZipWriter(sink), total = files.reduce((s, f) => s + f.size, 0), ahead = 4, pending = []; let done = 0;
  if (mcmeta) await zip.add('pack.mcmeta', new TextEncoder().encode(JSON.stringify(mcmeta, null, 2)));
  for (let i = 0; i < Math.min(ahead, files.length); i++) pending.push(fetchBytes(files[i].path));
  for (let i = 0; i < files.length; i++) {
    const data = await pending[i];
    if (i + ahead < files.length) pending.push(fetchBytes(files[i + ahead].path));
    await zip.add(files[i].name, data); pending[i] = null; done += data.length; onProgress && onProgress(done, total, i + 1, files.length);
  }
  await zip.finish(); sink.done(); return zip.offset;
}
async function packMeta(res, description) {
  const m = JSON.parse(new TextDecoder().decode(await fetchBytes(`java/${res}/pack.mcmeta`))); m.pack.description = description; return m;
}
