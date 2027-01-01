# Журнал проверенных экспериментов (`03_highpoly_relief_normal_ao_uv`)

Все значения зафиксированы в `README.md` и `docs/RELEASE_v4.0.md` по реальным `metadata.json` на **RTX 4090 (24 GB)**.

| Проект | Метод | Сетка / размер | Время / VRAM | Точность и качество |
|---|---|---:|---:|---|
| `space_orc_head_ultra` | Метод 1 (`4K Normal`) | `125,000 △` (`32.82 MB`) | `17.46 с` / `2.7 GB` | `0` fallback, `0` retry, mean err `0.000046` (`p99=0.000243`) |
| `space_orc_head_ultra` (`SuperTex 4K`) | Метод 1 (`Normal + AO/Cavity`) | `125,000 △` (`40.97 MB`) | `24.657 с` / `2.73 GB` | mean err `4.6e-05`, **`mean_ao=0.9234`** |
| `space_orc_head_ultra` | Метод 2 (`1.5M UV`) | `1,500,000 △` (`64.67 MB`) | `12.02 с` / `2.5 GB` | `1,685` UV-островов, **`0` stretched faces**, max edge `0.00777` |
| `space_orc_armored_ultra` | Метод 1 (`4K Normal`) | `123,172 △` (`46.37 MB`) | `16.64 с` / `2.7 GB` | `0` fallback, mean err `0.000178` (`p99=0.000795`) |
| `space_orc_armored_ultra` | Метод 2 (`1.5M UV`) | `1,497,858 △` (`79.80 MB`) | `12.32 с` / `2.5 GB` | `8,233` UV-островов, **`0` stretched faces**, `343,949` швов чисто |
| `big_ben_soldier` | Метод 1 (`4K Normal`) | `114,486 △` (`45.38 MB`) | `16.91 с` / `2.7 GB` | `30` fallback из `10.75M` (`0.0003%`), mean err `0.000133` |
| `big_ben_soldier` | Метод 2 (`1.48M UV`) | `1,480,486 △` (`77.54 MB`) | `12.87 с` / `2.49 GB` | `10,211` UV-островов, **`0` stretched faces**, max edge `0.00987` |
