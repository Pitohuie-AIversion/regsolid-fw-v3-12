// Filter only the two catalogues. Never hide entries in the printed edition.
const nav = document.querySelector('nav');
nav.querySelector('select').onchange = e => { location.hash = e.target.value; };
const search = nav.querySelector('input');
const matches = nav.querySelector('output');
function filter(query) {
  let found = 0, first;
  for (const marker of document.querySelectorAll('.searchable')) {
    const section = marker.parentElement;
    const before = found;
    for (const row of section.querySelectorAll('tbody tr')) {
      row.hidden = !row.innerText.toLowerCase().includes(query);
      if (!row.hidden) { found++; first ??= section; }
    }
    section.hidden = found === before;
  }
  matches.textContent = query ? found + ' 项' : '';
  return first;
}
search.oninput = () => {
  const query = search.value.trim().toLowerCase();
  const first = filter(query);
  if (query && first) first.scrollIntoView();
};
window.addEventListener('beforeprint', () => filter(''));
window.addEventListener('afterprint', () => filter(search.value.trim().toLowerCase()));

const scenes = JSON.parse(document.getElementById('snapshots').textContent);
const box = document.getElementById('network');
box.innerHTML = '<header><strong>井位与连接</strong><select aria-label="集群示例"></select></header>' +
  '<svg viewBox="0 0 800 500" aria-label="井位与管线俯视图，正 Y 轴向上"></svg>' +
  '<select aria-label="定位设备"></select><output aria-live="polite"></output><small>点选设备查看坐标与相邻节点。实心圆表示设备基准，数字为井号，空心圆标识管线端点，虚框为禁入区。' +
  '折线为中心线折点的 XY 投影，省略弯头圆角与高差。交叉处需结合三维净空判断。</small>';
const picker = box.querySelector('select');
const device = box.querySelector('[aria-label="定位设备"]');
const info = box.querySelector('output');
const colors = {jumper:'#d97020', flowline:'#16644f', control:'#156dc7'};
const enabled = new Set(Object.keys(colors));
for (const [i, item] of scenes.entries()) picker.add(new Option(item.name, i));
for (const [kind, color] of Object.entries(colors)) {
  const label = document.createElement('label');
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.checked = true;
  input.onchange = () => { if (input.checked) enabled.add(kind); else enabled.delete(kind); redraw(); };
  label.style.color = color;
  label.append(input, {jumper:'跨接管',flowline:'流线',control:'控制线'}[kind]);
  box.querySelector('header').append(label);
}
function draw(plot, {size:[w,h],units,routes,blocks,paths}, interactive) {
  function shape(tag, attrs, parent=plot) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k, v);
    parent.append(node);
    return node;
  }
  plot.replaceChildren();
  const scale = Math.min(736/w,456/h);
  const X = x => 400 + x*scale, Y = y => 250 - y*scale;
  shape('rect',{x:X(-w/2),y:Y(h/2),width:w*scale,height:h*scale,fill:'#e6f2f0',stroke:'#719691'});
  for (const [x,y,u,v] of blocks) {
    shape('rect',{x:X(x), y:Y(v),width:(u-x)*scale,height:(v-y)*scale,
                  fill:'#f7d1c8',stroke:'#995043','stroke-dasharray':'5 4'});
  }
  const links = routes.filter(([,k]) => !interactive || enabled.has(k));
  const elements = [];
  for (const [id,kind,a,b] of links) {
    const points = paths[id];
    const edge = shape('polyline',{points:points.map(([x,y]) => X(x)+','+Y(y)).join(' '),
        fill:'none',stroke:colors[kind],'stroke-width':kind === 'jumper' ? 2.5 : 3.5,
        'stroke-linejoin':'round','stroke-dasharray':kind==='control'?'6 4':'none'});
    shape('title',{},edge).textContent = id + ' · ' + a + ' ↔ ' + (b ?? '场界');
    elements.push([edge,a,b]);
    for (const [x,y] of [points[0],points[points.length-1]]) {
      const cap = shape('circle',{cx:X(x),cy:Y(y),r:3,stroke:colors[kind],fill:'white','stroke-width':1.6});
      elements.push([cap,a,b]);
    }
  }
  function select(id) {
    device.value = id || '';
    for (const g of plot.querySelectorAll('g')) g.setAttribute('aria-pressed', g.getAttribute('aria-label')===id);
    info.scrollTop = 0;
    for (const [edge,a,b] of elements) edge.style.opacity = !id || a===id || b===id ? 1 : .12;
    if (!id) {
      info.textContent = w+' × '+h+' m　/　'+Object.keys(units).length+' 件设备　/　选中 '+links.length+' 条线路，其中 '+links.filter(r=>!r[3]).length+' 条止于场界';
      return;
    }
    const [kind,x,y,z,yaw] = units[id];
    const peers = links.filter(r=>r.slice(2).includes(id)).map(([rid,,a,b])=>rid+' ↔ '+((a===id?b:a) ?? '场界'));
    info.textContent = id+' · '+kind+'　('+[x,y,z].map(n=>n.toFixed(3)).join(', ')+') m　转角 '+yaw+'°　'+peers.length+' 条关联线路';
    for (const peer of peers) {
      const tag = document.createElement('span');
      tag.textContent = peer;
      info.append(tag);
    }
  }
  if (interactive) {
    const previous = device.value;
    device.replaceChildren(new Option('全部设备', ''));
    for (const id of Object.keys(units)) device.add(new Option(id, id));
    if (units[previous]) device.value = previous;
    device.onchange = () => select(device.value || null);
    plot.onclick = () => select(null);
  }
  for (const [id,[kind,x,y]] of Object.entries(units)) {
    const tree = kind==='DVXT', r=tree?11.5:17;
    const g = shape('g',{transform:'translate('+X(x)+' '+Y(y)+')','aria-label':id});
    shape('circle',{r,fill:tree?'#115d68':'#143049', stroke:'#fff','stroke-width':2},g);
    shape('text',{'text-anchor':'middle',y:4,fill:'white','font-size':tree?13:10},g).textContent =
      id.replace(/^XT-0*/, '').replace('EXPORT','EXP');
    shape('title',{},g).textContent = id+' · '+kind;
    if (!interactive) continue;
    g.setAttribute('role','button');
    g.setAttribute('tabindex',0);
    g.onclick = e => { e.stopPropagation(); select(id); };
    g.onkeydown = e => { if (['Enter',' '].includes(e.key)) { e.preventDefault(); select(id); } };
  }
  if (interactive) select(device.value || null);
}
function redraw() { draw(box.querySelector('svg'), scenes[picker.value], true); }
picker.onchange = () => { device.value = ''; redraw(); };
redraw();
for (const figure of document.querySelectorAll('figure[data-scene]')) {
  draw(figure.querySelector('svg'), scenes[figure.dataset.scene], false);
}
