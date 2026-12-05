#!/usr/bin/env bash
# Осколок вида train (вызывается из ci/work.sh после проверки тождества): одно обучение с зерном осколка SEED.
# Окружение — как у ci/work.sh (OUT, SEED, MINUTES, T0, CONC, TMPROOT) и параметры манифеста (ci/manifest.py open):
#   IN_TRAIN_BIN   b-<32 hex>        закрытый исполняемый вход (зашифрован; sha256 сверяется с манифестом, ci/fetch_inputs.sh)
#   IN_TRAIN_DATA  d-<32 hex>.tar[,…] набор: части одного tar (каждая < 2 ГиБ — файл выпуска), склеиваются по порядку;
#                                    только плоские имена games-<цифры>.dgz
#   IN_TRAIN_CLOUD l-<32 hex>.txt     облачный набор вместо IN_TRAIN_DATA: список кусков из пачек-артефактов (ci/cloudset.py)
#   IN_TRAIN_ARCH  a-<32 hex>.json   форма сети
#   IN_TRAIN_ANCHOR f-<32 hex>.dfen  набор якорей (5е; только у кругов с якорями, иначе пусто) — подстановка @ANCHOR@
#   IN_TRAIN_ARGS  команда входа целиком, с подстановками @DATA@ @ARCH@ @OUT@ @SEED@ @THREADS@ [@ANCHOR@] (шаблон — ci/merge.py plan)
# Вход и набор расшифровываются во временный каталог TMPROOT (вне OUT: в артефакт не попадают), убираются ci/work.sh.
# Итог: OUT/train/net.dw, net.dw.train.json, train.log (вывод входа — только в файл), inputs.json (sha256 входов, код, время;
# prep_secs — время получения входов и набора до запуска входа: у облачного набора — скачивание пачек и расшифровка кусков).
# Ограничение по времени — остаток минут осколка минус запас на запечатывание; оборванное обучение оставляет контрольную
# точку (OUT/train/net.dw.ckpt) — её запечатывает шаг Seal, как у матчей. Потоки — nproc (итог от числа потоков не зависит).
# Бюджет времени входу: --max-secs = остаток срока минус FINISH_RESERVE (запись весов и отчёта) — вход сам сокращает обучение
# и пишет веса (отчёт: epochs_done, epochs_plan, stop), timeout остаётся последним рубежом. Вход старше флага его не знает и
# пропускает (разбор флагов входа — пары «--имя значение», незнакомые не мешают).
set -uo pipefail
cd "$(dirname "$0")/.."
TD=$OUT/train
TPREP=$(date +%s)
mkdir -p "$TD" "$TMPROOT/data" "$TMPROOT/home"
# Отказ с названной причиной: строка — в OUT/train/fail.txt (её читает приёмка на Mac: ghtrain::check_one) и в журнал осколка.
# Коды: 3 — вход не получен, 5 — порча или подмена, 6 — распаковка, 7 — мало места на диске, 8 — срок вышел на подготовке,
# 9 — кончилась память раннера (обучение остановлено сторожем, а не машиной: итог осколка запечатывается и доходит до Mac).
fail() { echo "$2" > "$TD/fail.txt"; echo "::error::$2"; exit "$1"; }
fetch() { ci/fetch_inputs.sh --to "$1" "$2" || fail 3 "вход круга не получен"; }
# Запас диска сверх набора: веса, контрольная точка, журнал, временные файлы расшифровки.
DISK_RESERVE=$(( 1024 * 1024 * 1024 ))
free_kb() { local k; k=$(df -Pk "$TMPROOT" 2>/dev/null | awk 'NR==2 {print $4}'); echo "${k:-999999999999}"; } # df не ответил — проверка не мешает
gb() { awk -v b="$1" 'BEGIN {printf "%.1f", b / 1073741824}'; }
# Место под $1 байт (плюс запас): нет — на машине GitHub убрать предустановленные наборы инструментов (они заданию не
# нужны, машина одноразовая) и проверить снова; всё равно нет — отказ 7 с числами ($2 — что не помещается).
room() {
  local need=$(( $1 + DISK_RESERVE )) free
  free=$(( $(free_kb) * 1024 ))
  if [ "$free" -lt "$need" ] && [ "${GITHUB_ACTIONS:-}" = true ]; then
    sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache /usr/share/swift /usr/local/share/powershell 2>/dev/null || true
    free=$(( $(free_kb) * 1024 ))
  fi
  [ "$free" -ge "$need" ] || fail 7 "мало места на диске раннера: свободно $(gb "$free") ГБ, нужно $(gb "$need") ГБ ($2)"
}
fetch "$TMPROOT/x" "$IN_TRAIN_BIN"
fetch "$TMPROOT/arch.json" "$IN_TRAIN_ARCH"
ANCHOR_SHA=""
if [ -n "${IN_TRAIN_ANCHOR:-}" ]; then
  fetch "$TMPROOT/anchor.dfen" "$IN_TRAIN_ANCHOR"
  ANCHOR_SHA=$(sha256sum "$TMPROOT/anchor.dfen" | cut -d' ' -f1)
fi
chmod 700 "$TMPROOT/x"
if [ -n "${IN_TRAIN_CLOUD:-}" ]; then
  # облачный набор: список кусков l-….txt, куски — из пачек-артефактов самоигры этого репозитория
  # (REST по id, права actions: read у задания); пачка качается целиком, нужные куски вырезаются по смещению,
  # расшифровываются, у каждого сверяются sha256 и заголовок (вариант, правила, учитель, узлы); пачка сразу убирается.
  # sha256 набора пересчитывается по кускам и сверяется со списком (Mac сверит его с заказом по inputs.json)
  fetch "$TMPROOT/set.list" "$IN_TRAIN_CLOUD"
  python3 ci/cloudset.py check "$TMPROOT/set.list" > /dev/null || fail 5 "список облачного набора не годится"
  API="${GITHUB_API_URL:-https://api.github.com}"
  NPARTS=0
  # место — до первой пачки: весь набор открытыми кусками и наибольшая пачка рядом (на диске — набор и одна пачка, не больше);
  # не помещается — отказ сразу, с числами, а не обрыв посреди скачивания
  read -r SET_BYTES PACK_MAX < <(python3 ci/cloudset.py need "$TMPROOT/set.list") || fail 5 "список облачного набора не годится"
  room $(( SET_BYTES + PACK_MAX )) "облачный набор $(gb "$SET_BYTES") ГБ и пачка до $(gb "$PACK_MAX") ГБ"
  for id in $(python3 ci/cloudset.py packs "$TMPROOT/set.list"); do
    # по одной пачке: скачать -> вырезать и расшифровать её куски -> убрать пачку; перед каждой — снова проверка места
    read -r PACK_BYTES CHUNK_BYTES < <(python3 ci/cloudset.py need "$TMPROOT/set.list" "$id") || fail 5 "список облачного набора не годится"
    room $(( PACK_BYTES + CHUNK_BYTES )) "пачка $(gb "$PACK_BYTES") ГБ и её куски $(gb "$CHUNK_BYTES") ГБ"
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 --connect-timeout 20 -H "Authorization: Bearer ${GH_TOKEN:-}" -H "Accept: application/vnd.github+json" \
      -o "$TMPROOT/pack" "$API/repos/${GITHUB_REPOSITORY:-}/actions/artifacts/$id/zip" || fail 3 "пачка облачного набора не получена (скачивание артефакта)"
    python3 ci/cloudset.py take "$TMPROOT/set.list" "$id" "$TMPROOT/pack" "$TMPROOT/data" || fail 5 "куски пачки облачного набора не сошлись с описью (sha256, заголовок или расшифровка) либо не поместились"
    rm -f "$TMPROOT/pack"
    NPARTS=$((NPARTS + 1))
  done
  python3 ci/cloudset.py seal "$TMPROOT/set.list" "$TMPROOT/data" > "$TMPROOT/dsha" || fail 5 "sha256 облачного набора не равен заказанному"
else
  # набор: части получаются по одной (каждая сверена с манифестом), склеиваются потоком в tar -x и сразу убираются — на диске
  # раннера не бывает набора дважды; sha256 склейки считается здесь же и уходит в inputs.json (Mac сверяет с заказом)
  IFS=, read -r -a DPARTS <<< "$IN_TRAIN_DATA"
  { for n in "${DPARTS[@]}"; do fetch "$TMPROOT/dp" "$n" >&2; cat "$TMPROOT/dp"; rm -f "$TMPROOT/dp"; done; } \
    | python3 -c 'import hashlib, sys
h = hashlib.sha256()
for b in iter(lambda: sys.stdin.buffer.read(1 << 20), b""):
    h.update(b)
    sys.stdout.buffer.write(b)
sys.stdout.buffer.flush()
open(sys.argv[1], "w").write(h.hexdigest())' "$TMPROOT/dsha" \
    | tar -x -f - -C "$TMPROOT/data" --no-same-owner --no-same-permissions
  RCS=("${PIPESTATUS[@]}")
  [ "${RCS[0]}" = 0 ] || fail 3 "вход круга не получен"
  [ "${RCS[1]}" = 0 ] && [ "${RCS[2]}" = 0 ] || fail 6 "набор не распакован (место на диске раннера: свободно $(gb $(( $(free_kb) * 1024 ))) ГБ)"
  NPARTS=${#DPARTS[@]}
fi
# только плоские файлы games-<6–7 цифр>.dgz, без ссылок и каталогов (проверка после распаковки: набор потоком)
if find "$TMPROOT/data" -mindepth 1 \( ! -type f -o -links +1 \) | grep -q .; then fail 5 "ссылки или каталоги в наборе"; fi
if ls -A "$TMPROOT/data" | grep -vqE '^games-[0-9]{6,7}\.dgz$'; then fail 5 "посторонние имена в наборе"; fi
sum() { sha256sum "$1" | cut -d' ' -f1; }
python3 - "$TD/inputs.json" "$(sum "$TMPROOT/x")" "$(cat "$TMPROOT/dsha")" "$(sum "$TMPROOT/arch.json")" "$(ls "$TMPROOT/data" | wc -l)" "$CONC" "$ANCHOR_SHA" "$NPARTS" "$(( $(date +%s) - TPREP ))" "$(( $(free_kb) / 1024 ))" \
  "$(awk '/^MemTotal:/ {print int($2 / 1024)}' "${MEMINFO:-/proc/meminfo}" 2>/dev/null)" <<'PY'
import json, sys
f, b, d, a, n, t, k, p, ps, df, mem = sys.argv[1:]
m = {"bin_sha256": b, "data_sha256": d, "arch_sha256": a, "files": int(n), "threads": int(t), "data_parts": int(p), "prep_secs": int(ps),
     "disk_free_mb": int(df or 0), "mem_total_mb": int(mem or 0)}
if k:
    m["anchor_sha256"] = k
json.dump(m, open(f, "w"), indent=1)
PY
ARGS=()
for w in $IN_TRAIN_ARGS; do
  case "$w" in
    @DATA@) ARGS+=("$TMPROOT/data") ;;
    @ARCH@) ARGS+=("$TMPROOT/arch.json") ;;
    @OUT@) ARGS+=("$TD/net.dw") ;;
    @SEED@) ARGS+=("$SEED") ;;
    @THREADS@) ARGS+=("$CONC") ;;
    @ANCHOR@) ARGS+=("$TMPROOT/anchor.dfen") ;;
    *) ARGS+=("$w") ;;
  esac
done
LEFT=$(( MINUTES * 60 - ($(date +%s) - T0) - 120 ))
# подготовка (входы, набор) съела срок задания: обучать уже некогда — отказ с причиной, а не минутный запуск
[ "$LEFT" -ge 60 ] || fail 8 "срок задания ($MINUTES мин) вышел на подготовке набора: $(( $(date +%s) - TPREP )) с — закажите больше минут"
# бюджет времени входу (в inputs.json — max_secs; 0 — не задан: остатка срока меньше запаса на запись)
FINISH_RESERVE=${FINISH_RESERVE:-180}
MAXS=0
if [ "$LEFT" -gt $(( FINISH_RESERVE + 60 )) ]; then
  MAXS=$(( LEFT - FINISH_RESERVE ))
  ARGS+=(--max-secs "$MAXS")
fi
t=$(date +%s)
# HOME — временный: вход не читает и не пишет ничего вне своих путей на машине
HOME="$TMPROOT/home" timeout --signal=TERM --kill-after=60 "$LEFT" "$TMPROOT/x" "${ARGS[@]}" > "$TD/train.log" 2>&1 &
XP=$!
# Сторож памяти: обучение без потока (--stream) держит весь набор в памяти; когда память машины кончается, GitHub гасит
# раннер целиком (код 143, шаги запечатывания не идут — на Mac «нет ни одного осколка»). Сторож останавливает обучение
# раньше: доступной памяти меньше MEM_FLOOR_MB — TERM входу, отказ 9 с причиной; итог осколка доходит до Mac.
MEM_FLOOR_MB=${MEM_FLOOR_MB:-768}
( while sleep 1; do
    a=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' "${MEMINFO:-/proc/meminfo}" 2>/dev/null)
    [ -n "$a" ] || continue
    if [ "$a" -lt "$MEM_FLOOR_MB" ]; then
      echo "$a" > "$TMPROOT/oom"
      kill -TERM "$XP" 2>/dev/null
      sleep 20
      pkill -KILL -P "$XP" 2>/dev/null; kill -KILL "$XP" 2>/dev/null
      break
    fi
  done ) &
WD=$!
wait "$XP"
RC=$?
kill "$WD" 2>/dev/null; wait "$WD" 2>/dev/null
WHY=""
if [ -f "$TMPROOT/oom" ]; then
  RC=9
  STREAM="без потока (--stream) набор целиком в памяти — закажите обучение с --stream --stream-buffer-mb N"
  case " $IN_TRAIN_ARGS " in *" --stream "*) STREAM="уменьшите --stream-buffer-mb" ;; esac
  WHY="память раннера кончилась (доступно $(cat "$TMPROOT/oom") МБ, набор $(gb $(( $(du -sk "$TMPROOT/data" | cut -f1) * 1024 ))) ГБ): обучение остановлено; $STREAM"
elif [ "$RC" = 124 ] || [ "$RC" = 137 ]; then
  WHY="обучение оборвано по сроку задания ($MINUTES мин; на подготовку набора ушло $(( t - TPREP )) с)"
elif [ "$RC" != 0 ]; then
  WHY="вход обучения завершился с кодом $RC"
fi
[ -z "$WHY" ] || { echo "$WHY" > "$TD/fail.txt"; echo "::error::$WHY"; }
python3 - "$TD/inputs.json" "$RC" "$(( $(date +%s) - t ))" "$MAXS" <<'PY'
import json, sys
f = sys.argv[1]; m = json.load(open(f)); m.update({"rc": int(sys.argv[2]), "secs": int(sys.argv[3]), "max_secs": int(sys.argv[4])}); json.dump(m, open(f, "w"), indent=1)
PY
# итог есть — контрольная точка не нужна (весит в разы больше весов); нет — она остаётся для продолжения
# (с усреднением весов --avg рядом файл среднего net.dw.ckpt.avg — с ней же)
[ "$RC" = 0 ] && [ -s "$TD/net.dw" ] && rm -f "$TD/net.dw.ckpt" "$TD/net.dw.ckpt.avg"
exit "$RC"
