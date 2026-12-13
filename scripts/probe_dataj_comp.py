"""从 dataj.cc 阵容榜页面里抽出 initialRows（阵容统计），和本地库逐条比对。

页面是 Next.js RSC：数据塞在 `self.__next_f.push` 里，而且是**双重转义**的 JSON
（字面量里是 \\" 而不是 "）。整页降到一层转义后，用 raw_decode 让它自己判断结束位置。
"""
import json
import sys

RAW = r'C:/Users/Jeremypoon/.config/alma/scratch/dj_comp.html'


def main() -> int:
    raw = open(RAW, encoding='utf-8', errors='replace').read()
    flat = raw.replace('\\"', '"').replace('\\n', '\n')
    key = '"initialRows"'
    start = flat.find(key)
    if start < 0:
        print('页面上没有 initialRows')
        return 1
    bracket = flat.find('[', start + len(key))
    rows, end = json.JSONDecoder().raw_decode(flat, bracket)
    print('线上阵容条数', len(rows))
    if not rows:
        return 1
    print('字段:', list(rows[0]))
    for r in rows[:8]:
        print('  ', r.get('compId'), r.get('name'))
    json.dump(rows, open(RAW.replace('.html', '.rows.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('已写出', RAW.replace('.html', '.rows.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
