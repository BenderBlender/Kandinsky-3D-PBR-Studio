# `06_trellis3_cumesh_and_presets` — Памятка для всех агентов

## Короткий роутер
1. **Детали и точность — прежде всего (дефолт):**
   - `CuMesh GPU UV` (`uv_method="auto"`), `GPU BVH` в Методе 1 (`4K Normal`) и `X-Ray` — **включены всегда**, потерь 3D-деталей `0`.
   - `POST /api/mesh/postprocess`: дефолт **`original`** (алиас `sharp_kandinsky_qem`: оригинальный резкий QEM Kandinsky, `~0.2 с` GPU, максимум мелких деталей).
   - `Stage 1` Geo: `mesh_simplifier="original"` по умолчанию (`for_texture_100k`, `redecode_for_tex_100k`).
   - `CFG Rescale`: дефолт **`0.0`** во всех 14 базовых пресетах Geo.
   - `Unbake 4K Normal → 3D`: дефолт **`keep_original_sharp`** (выключен).
2. **Когда осознанно брать `CuMesh` / сглаживание (Группа Б):**
   - Аккуратная сетка под UV + ремонт дыр + удаление мусора + `−64%` швов (чуть сглаживает микрокромки из-за `lambda_skinny=5e-3`): Geo `balanced_cumesh` / `for_texture_100k_cumesh` / `redecode_for_tex_100k_cumesh`, Postprocess **`cumesh_taubin0`** (`Taubin=0`) или **`cumesh_taubin1`** (`Taubin=1`).
   - Стилизация / полировка шума: **`stylized_mild_cfg`** (`0.35`), **`stylized_smooth_cfg`** (`0.65`), **`cumesh_taubin2`** (`Taubin=2`).
   - Битая топология / самопересечения: **`cumesh_remesh_dc`** (`384³`).
   - Грубая внешняя болванка `10k–40k` без High-Poly: **`unbake_pcg_coarse`**.
3. **Сравнение 3D (строгий стандарт):**
   - Сравнивать старое и новое упрощение **строго при одинаковом числе треугольников**!
   - Показывать крупно (`≥ 1024 px` / ракурс, `2700×1680` A/B split) во вьюпорте Студии (`MatCap RedWax` / `Terracotta`, тёмная `Clay + GTAO`, `Wire`, `PBR`, `UV`, `X-Ray`) — **без засвеченных белых рендеров**!

## Инварианты среды
- `TEMP`, `TMP`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` → `M:\Neyrosety\Kandinsky3D-geo\.tmp`; `TORCH_COMPILE_DISABLE=1`; ноль записей на `C:`.
- Не редактировать `Kandinsky3D/`; не создавать симлинки/хардлинки; не останавливать живой сервер владельца `http://127.0.0.1:7868` без согласия.
