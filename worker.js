// 語音辨識：Silero 偵測有沒有人說話，Whisper 判斷語言（韓、英、中）並轉成文字
import { AutoModel, AutoProcessor, AutoTokenizer, WhisperForConditionalGeneration, Tensor, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
env.allowLocalModels = false;
const RATE = 16000, FRAME = 512, LANGS = ['ko', 'en', 'zh'];
const sec = s => Math.round(s * RATE / FRAME);
const PRE = sec(.35), HANG = sec(.45), MINLEN = sec(.3), MAX = sec(9), CUT = sec(5), STEP = sec(1);
let vad, model, proc, tok, ids, gpu = false;

const load = async () => {
  const seen = {};
  const progress_callback = p => { if (p.status !== 'progress' || !p.total) return; seen[p.file + p.name] = [p.loaded, p.total]; let a = 0, b = 0; for (const [x, y] of Object.values(seen)) { a += x; b += y } if (b > 5e6) postMessage({ t: 'load', a, b }) };
  let f16 = false;
  try { const ad = await navigator.gpu?.requestAdapter(); gpu = !!ad; f16 = !!ad?.features.has('shader-f16') } catch { }
  vad = await AutoModel.from_pretrained('onnx-community/silero-vad', { config: { model_type: 'custom' }, dtype: 'fp32', device: 'wasm' });
  const get = async (id, o) => {
    [proc, tok, model] = await Promise.all([AutoProcessor.from_pretrained(id), AutoTokenizer.from_pretrained(id), WhisperForConditionalGeneration.from_pretrained(id, { ...o, progress_callback })]);
    const m = model.generation_config.lang_to_id; ids = LANGS.map(l => Number(m[`<|${l}|>`]));
    postMessage({ t: 'warm' }); await recognise(new Float32Array(RATE)); // 先暖機
  };
  if (gpu) try { await get('onnx-community/whisper-large-v3-turbo', { device: 'webgpu', dtype: f16 ? 'q4f16' : 'q4' }) } catch (e) { console.warn(e); gpu = false; try { await model?.dispose() } catch { } }
  if (!gpu) await get('onnx-community/whisper-base', { device: 'wasm', dtype: 'q8' });
  postMessage({ t: 'ready', gpu });
};

let lastLang = '', lastText = '', lastAt = 0;
const recognise = async audio => {
  const inputs = await proc(audio), dur = audio.length / RATE;
  const sot = Number(model.generation_config.decoder_start_token_id);
  const first = await model({ ...inputs, decoder_input_ids: new Tensor('int64', [BigInt(sot)], [1, 1]) });
  const row = first.logits.data, s = ids.map(i => Number(row[i]));
  // 很短的聲音不容易分辨，稍微偏向上一句的語言
  if (lastLang && dur < 2) s[LANGS.indexOf(lastLang)] += 1;
  const lang = LANGS[s.indexOf(Math.max(...s))];
  const out = await model.generate({ ...inputs, language: lang, task: 'transcribe', max_new_tokens: Math.min(200, Math.round(16 + dur * 16)) });
  return { lang, text: clean(tok.batch_decode(out, { skip_special_tokens: true })[0]) };
};
// Whisper 在音樂或雜音裡常見的幻聽，以及重複跳針
const JUNK = /amara\.org|字幕(由|by|提供|製作|制作)|請不吝點贊|请不吝点赞|MBC 뉴스|한글자막|자막 제공|subtitles by|^\W*$/i;
const dedupe = t => {
  const num = u => /^[\d\s.,:%]+$/.test(u), gap = '[\\s,，、。.!！?？~…]*';
  t = t.replace(/([^\d\s])\1{3,}/gu, '$1$1$1').replace(/(\d{1,3}[.,\s]+)\1{5,}/g, '$1');
  t = t.replace(new RegExp(`(.{2,40}?)(?:${gap}\\1){2,}`, 'gsu'), (m, u) => num(u) || /^(.)\1*$/u.test(u) ? m : u);
  return t.replace(new RegExp(`(.{6,80}?)(?:${gap}\\1)+`, 'gsu'), (m, u) => num(u) || /^(.)\1*$/u.test(u) ? m : u).trim();
};
const clean = t => { t = dedupe(t.replace(/�/g, '').trim()); return JUNK.test(t) ? '' : t };

// 切句
const CTX = 64; // Silero 需要接上前一塊的結尾
let ctx, state, ring, seg, probs, quiet, since, n = 0;
const finals = []; let interim = null, busy = false, run = 0;
const reset = () => { lastText = ''; ctx = new Float32Array(CTX); state = new Tensor('float32', new Float32Array(256), [2, 1, 128]); ring = []; seg = null; probs = []; quiet = 0; since = 0; finals.length = 0; interim = null; lastLang = ''; run++ };
const sr = new Tensor('int64', [BigInt(RATE)], []);
const join = f => { const a = new Float32Array(f.length * FRAME); f.forEach((x, i) => a.set(x, i * FRAME)); return a };
const pump = async () => {
  if (busy) return; busy = true;
  while (finals.length || interim) {
    if (finals.length > 3) { finals.shift(); postMessage({ t: 'slow' }) }
    const j = finals.shift() || interim, r = run; if (j === interim) interim = null;
    try {
      const { lang, text } = await recognise(join(j.f));
      if (r !== run) continue;
      if (text && j.fin) { const same = text.length > 3 && text === lastText && Date.now() - lastAt < 6000; lastLang = lang; lastText = text; lastAt = Date.now(); if (same) continue }
      if (text || j.fin) postMessage({ t: 'text', lang, text, fin: j.fin, n: j.n });
    } catch (e) { postMessage({ t: 'err', m: String(e?.message || e) }) }
  }
  busy = false;
};
const end = frames => { if (frames.length >= MINLEN) finals.push({ f: frames, fin: true, n: n++ }); interim = null; pump() };
const frame = async x => {
  const y = new Float32Array(CTX + FRAME); y.set(ctx); y.set(x, CTX); ctx = x.slice(-CTX);
  const o = await vad({ input: new Tensor('float32', y, [1, CTX + FRAME]), sr, state }); state = o.stateN;
  const p = o.output.data[0];
  if (!seg) {
    ring.push(x); if (ring.length > PRE) ring.shift();
    if (p > .5) { seg = ring; ring = []; probs = seg.map(() => 1); quiet = 0; since = 0; postMessage({ t: 'talk' }) }
    return;
  }
  seg.push(x); probs.push(p); since++; quiet = p < .35 ? quiet + 1 : 0;
  if (quiet >= HANG) { const f = seg.slice(0, seg.length - HANG + PRE); ring = seg.slice(-PRE); seg = null; if (f.length > PRE + 4) end(f); else interim = null; return }
  if (seg.length >= MAX) { let k = CUT; for (let i = CUT; i < probs.length; i++)if (probs[i] <= probs[k]) k = i; const rest = seg.slice(k + 1), rp = probs.slice(k + 1); end(seg.slice(0, k + 1)); seg = rest; probs = rp; since = 0; return }
  if (gpu && since >= STEP && !busy && !finals.length) { since = 0; interim = { f: seg.slice(), fin: false, n }; pump() }
};
reset();
const inbox = []; let eating = false;
const eat = async () => { if (eating) return; eating = true; while (inbox.length) { try { await frame(inbox.shift()) } catch (e) { postMessage({ t: 'err', m: String(e?.message || e) }) } } eating = false };
onmessage = ({ data: d }) => {
  if (d.t === 'load') load().catch(e => postMessage({ t: 'fail', m: String(e?.message || e) }));
  else if (d.t === 'reset') { inbox.length = 0; reset() }
  else if (d.t === 'audio') { inbox.push(d.x); eat() }
};
