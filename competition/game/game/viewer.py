"""Static HTML replay of one witness on both builds, side by side, with no external assets."""

import argparse
import json
import sys

from game.generate import read_items
from game.items import Item
from game.prompts import rule_lists
from game.transition import step
from game.world import ALIVE, LOST, WON, Level, State, initial_state

STATUS_NAMES = {ALIVE: "running", WON: "won", LOST: "lost"}


def build_frames(item: Item) -> list[dict]:
    if item.witness is None:
        raise ValueError(f"{item.item_id} has no witness to replay")
    level = item.game_map.level()
    frames = []
    for build in ("A", "B"):
        rules = item.rules_for(build)
        state, status = initial_state(level)
        states = [(None, state, status)]
        for action in item.witness:
            state, status = step(level, rules, state, status, action)
            states.append((action, state, status))
        frames.append(states)
    steps = []
    for index in range(len(item.witness) + 1):
        steps.append(
            {
                "step": index,
                "action": item.witness[index - 1] if index else None,
                "A": _frame(item, level, *frames[0][index]),
                "B": _frame(item, level, *frames[1][index]),
            }
        )
    return steps


def _frame(item: Item, level: Level, action, state: State, status: int) -> dict:
    return {
        "rows": _rows(level, state, status),
        "status": STATUS_NAMES[status],
        "keys": _key_inventory(level, state),
        "bridges": [
            f"{level.bridge_labels[symbol]} {'up' if symbol in state.bridges else 'down'}"
            for symbol in level.bridge_symbols
        ],
    }


def _rows(level: Level, state: State, status: int) -> list[str]:
    rows = []
    for row in range(level.height):
        cells = []
        for col in range(level.width):
            pos = (row, col)
            cells.append(_cell(level, state, pos, status))
        rows.append(" ".join(cells))
    return rows


def _cell(level: Level, state: State, pos: tuple[int, int], status: int) -> str:
    terrain = level.at(pos)
    if status == WON and pos in level.goals and pos == state.pos:
        return terrain + "!"
    if pos == state.pos:
        return terrain + "@"
    if pos in state.blocks:
        return terrain + "x"
    if pos in level.key_at and pos not in state.taken:
        return terrain + level.key_labels[level.key_at[pos]]
    if pos in level.door_at:
        return terrain + ("/" if pos in state.doors else level.door_labels[level.door_at[pos]])
    if pos in level.switch_at:
        return terrain + level.switch_labels[level.switch_at[pos]]
    if pos in level.bridge_at:
        label = level.bridge_labels[level.bridge_at[pos]]
        return terrain + (label.upper() if level.bridge_at[pos] in state.bridges else label)
    if terrain == "G":
        return terrain + "."
    return terrain + "."


def _key_inventory(level: Level, state: State) -> list[str]:
    return [f"{level.key_labels[symbol]}={state.keys[index]}" for index, symbol in enumerate(level.key_symbols)]


def render_html(item: Item) -> str:
    steps = build_frames(item)
    rules = rule_lists(item)
    payload = {
        "item_id": item.item_id,
        "answer": item.answer(),
        "limit": item.limit,
        "optimal": item.optimal,
        "changed": item.changed,
        "features": list(item.features),
        "topology": item.topology,
        "steps": steps,
        "rules": rules,
    }
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return _TEMPLATE.replace("__DATA__", data)


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Two-build replay</title>
<style>
:root { color-scheme: dark; --bg:#10131a; --panel:#171c26; --line:#2a3242; --ink:#e8edf5; --muted:#93a1b5; --win:#49c17b; --lost:#e0645f; --accent:#7ea6ff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 20px 60px; }
h1 { font-size: 20px; margin: 0 0 4px; letter-spacing: .02em; }
.meta { color: var(--muted); font-size: 13px; margin-bottom: 24px; }
.meta b { color: var(--ink); font-weight: 600; }
.panels { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
@media (max-width: 820px) { .panels { grid-template-columns: 1fr; } }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px; }
.panel h2 { font-size: 15px; margin: 0 0 12px; display:flex; justify-content:space-between; }
.status { font-size: 13px; color: var(--muted); }
.status.won { color: var(--win); }
.status.lost { color: var(--lost); }
pre { margin: 0; padding: 14px; background: #0c0f15; border-radius: 8px; overflow-x: auto; font-size: 15px; line-height: 1.35; }
.controls { display: flex; align-items: center; gap: 12px; margin: 22px 0 6px; flex-wrap: wrap; }
button { background: #222a38; color: var(--ink); border: 1px solid var(--line); border-radius: 7px; padding: 7px 14px; font: inherit; cursor: pointer; }
button:hover { border-color: var(--accent); }
button:disabled { opacity: .35; cursor: default; }
.step { color: var(--muted); }
.action { color: var(--accent); }
input[type=range] { flex: 1; min-width: 180px; accent-color: var(--accent); }
.answer { margin-top: 20px; padding: 14px 16px; border: 1px solid var(--line); border-radius: 8px; background: #0e131b; }
.answer b { color: var(--win); }
details { margin-top: 22px; color: var(--muted); }
summary { cursor: pointer; }
.rules { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 12px; }
.rules ul { margin: 6px 0 0; padding-left: 18px; }
.rules li { margin: 3px 0; }
.legend { color: var(--muted); font-size: 12px; margin-top: 10px; }
</style>
</head>
<body>
<main>
<h1>Two-build replay</h1>
<div class="meta" id="meta"></div>
<div class="panels">
  <section class="panel"><h2>Build A <span class="status" id="statusA"></span></h2><pre id="gridA"></pre><div class="legend" id="invA"></div></section>
  <section class="panel"><h2>Build B <span class="status" id="statusB"></span></h2><pre id="gridB"></pre><div class="legend" id="invB"></div></section>
</div>
<div class="controls">
  <button id="prev">Prev</button>
  <button id="play">Play</button>
  <button id="next">Next</button>
  <span class="step" id="stepLabel"></span>
  <input type="range" id="slider" min="0" value="0">
</div>
<div class="answer" id="answer"></div>
<details>
  <summary>Rule lists and cell legend</summary>
  <div class="rules" id="rules"></div>
  <div class="legend">@ player &nbsp; / open door &nbsp; b bridge down &nbsp; B bridge up &nbsp; ! player on a goal &nbsp; second character is the object, first is the terrain</div>
</details>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById('data').textContent);
const slider = document.getElementById('slider');
const stepLabel = document.getElementById('stepLabel');
const answer = document.getElementById('answer');
slider.max = String(data.steps.length - 1);
document.getElementById('meta').innerHTML =
  'item <b>' + data.item_id + '</b> &middot; ' + data.topology + ' &middot; changed <b>' + data.changed +
  '</b> &middot; features ' + data.features.join(', ') + ' &middot; limit <b>' + data.limit + '</b>';
answer.innerHTML = 'Certified answer: <b>' + data.answer + '</b> &middot; shortest ' + data.optimal + ' moves';
document.getElementById('rules').innerHTML = ['A','B'].map(function (build) {
  return '<div><b>Build ' + build + '</b><ul>' + data.rules[build].slice(1).map(function (line) {
    return '<li>' + line.replace(/^- /, '') + '</li>';
  }).join('') + '</ul></div>';
}).join('');
let index = 0;
let timer = null;
function render() {
  const frame = data.steps[index];
  for (const build of ['A','B']) {
    document.getElementById('grid' + build).textContent = frame[build].rows.join('\\n');
    const status = document.getElementById('status' + build);
    status.textContent = frame[build].status;
    status.className = 'status ' + frame[build].status;
    document.getElementById('inv' + build).textContent =
      (frame[build].keys.length ? 'keys: ' + frame[build].keys.join(' ') + '  ' : '') +
      (frame[build].bridges.length ? frame[build].bridges.join(' ') : '');
  }
  stepLabel.innerHTML = 'step ' + index + ' / ' + (data.steps.length - 1) +
    (frame.action ? ' &middot; pressed <span class="action">' + frame.action + '</span>' : '');
  slider.value = String(index);
  document.getElementById('prev').disabled = index === 0;
  document.getElementById('next').disabled = index === data.steps.length - 1;
  if (index === data.steps.length - 1) stop();
}
function stop() { if (timer) { clearInterval(timer); timer = null; document.getElementById('play').textContent = 'Play'; } }
function play() {
  if (timer) { stop(); return; }
  if (index === data.steps.length - 1) index = 0;
  document.getElementById('play').textContent = 'Pause';
  timer = setInterval(function () {
    if (index < data.steps.length - 1) { index += 1; render(); } else { stop(); }
  }, 650);
}
document.getElementById('prev').onclick = function () { stop(); index = Math.max(0, index - 1); render(); };
document.getElementById('next').onclick = function () { stop(); index = Math.min(data.steps.length - 1, index + 1); render(); };
document.getElementById('play').onclick = play;
slider.oninput = function () { stop(); index = Number(slider.value); render(); };
render();
</script>
</body>
</html>
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write a static side-by-side replay of one witness.")
    parser.add_argument("--items", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--item-id", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    items = read_items(args.items)
    item = None
    if args.item_id:
        item = next((candidate for candidate in items if candidate.item_id == args.item_id), None)
    elif 0 <= args.index < len(items):
        item = items[args.index]
    if item is None:
        raise SystemExit(f"no item at index {args.index} in {args.items}")
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(render_html(item))
    sys.stdout.write(args.out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
