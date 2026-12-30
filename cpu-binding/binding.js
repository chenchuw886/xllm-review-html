// The static grid remains readable without scripting.
const tiles = document.querySelectorAll('.tile');
const output = document.querySelector('.readout');
const nav = document.querySelector('.topnav');
nav.scrollLeft = nav.scrollWidth;

function selectTile(tile) {
  for (const other of tiles) other.setAttribute('aria-pressed', String(other === tile));

  const node = tile.closest('.node');
  const numa = node.dataset.node;
  const group = Array.from(node.querySelectorAll('.worker'));
  const range = tile.querySelector('span').textContent;
  let title, explanation;
  if (tile.classList.contains('worker')) {
    const id = tile.dataset.worker;
    const order = group.map(item => item.dataset.worker).join('、');
    const position = group.indexOf(tile);
    const first = Number(node.querySelector('header span').textContent.split('–')[0]);
    title = 'Worker ' + id + ' → NPU ' + id + ' → NUMA ' + numa + ' → CPU ' + range;
    explanation = 'NPU ' + order + ' 都亲和 NUMA ' + numa + '。按卡号升序，NPU ' + id +
      ' 排第 ' + (position + 1) + '，起始 CPU 为 ' + first + ' + ' + position + ' × 16 = ' + (first + position * 16) + '。';
  } else if (tile.classList.contains('uvb')) {
    title = 'UVB 轮询线程 · NUMA 0 · CPU ' + range;
    explanation = '宿主机的 UVB 轮询线程共享 CPU 1–95。第一簇排除 CPU 0，所有线程都可在其余 95 个逻辑 CPU 上调度。';
  } else {
    title = '未分配 · NUMA ' + numa + ' · CPU ' + range;
    explanation = (numa === '2' ? '本例没有 NPU 亲和 NUMA 2。' : '该节点的 4 张卡只需要前 4 个核簇。') +
      '框架没有把这组 CPU 分给 Worker 或 UVB，其他进程仍可使用。';
  }
  output.querySelector('b').textContent = title;
  output.querySelector('span').textContent = explanation;
  if (window.matchMedia('(max-width: 680px)').matches) {
    output.scrollIntoView({ block: 'nearest' });
  }
}

for (const tile of tiles) {
  tile.disabled = false;
  tile.addEventListener('click', () => selectTile(tile));
}
document.querySelector('.hint').hidden = false;

// This example assumes a contiguous cpuset (0–191) and 16 logical NPUs.
const slices = document.querySelectorAll('.dp-group button');
const allocation = document.querySelector('.allocation');
for (const slice of slices) {
  slice.disabled = false;
  slice.addEventListener('click', () => {
    for (const other of slices) other.setAttribute('aria-pressed', String(other === slice));
    const npu = Number(slice.dataset.npu);
    const start = npu * 12;
    allocation.querySelector('strong').textContent =
      'DP ' + Math.floor(npu / 8) + ' · NPU ' + npu + ' → CPU ' + start + '–' + (start + 11);
    const roles = [start, start + 1, (start + 2) + '–' + (start + 9), start + 10, start + 11];
    allocation.querySelectorAll('.roles span').forEach((label, i) => { label.textContent = roles[i]; });
    if (window.matchMedia('(max-width: 820px)').matches) {
      allocation.scrollIntoView({ block: 'nearest' });
    }
  });
}
document.querySelector('.slice-key span').hidden = false;
