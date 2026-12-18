# Trabajo_Final_IIA_Manuel_Pomares_UMH
# Aprendizaje por refuerzo tabular en `MountainCar-v0`

Trabajo final de la asignatura **Introducción a la Inteligencia Artificial** (Curso 2026/2027), Grado en Ciencia de Datos e Inteligencia Artificial — **Universidad Miguel Hernández de Elche (UMH)**.

- **Autor:** Manuel Pomares Moltó
- **Profesor:** Juan José Cabrera Mora
- **Entorno:** `MountainCar-v0` (`Gymnasium`) con discretización uniforme de estados
- **Métodos comparados:**
  1. `RandomAgent` (*baseline* aleatorio)
  2. `QLearning` (tabular, visto en clase; Watkins y Dayan, 1992)
  3. `DoubleQLearning` (tabular, no visto en clase; van Hasselt, 2010)

---

## Estructura del repositorio

```text
Trabajo_Final_IIA_Manuel_Pomares_UMH/
├── configs/
│   ├── base.yaml            # Configuración inicial (alpha=0.1, bins=[20, 20], 5 000 ep., seed=42)
│   ├── sweep.yaml           # Barrido 2D (alpha × bins, 50 ejecuciones, seed=42)
│   └── final.yaml           # Experimento final (alpha=0.2, bins=[25, 25], 10 000 ep., seeds=0..4)
├── figures/
│   ├── learning_curves.png          # Curvas de aprendizaje (media ± std, n=5 semillas)
│   ├── sweep_heatmaps.png           # Mapas de calor del barrido alpha × bins
│   ├── value_and_policy_maps.png    # Mapas 2D de V(s) y política voraz π(s)
│   ├── summary_table.csv            # Métricas finales sin redondear
│   └── summary_table.md             # Tabla resumen formateada
├── results/
│   ├── sweep/                       # Resultados crudos del barrido y sweep_summary.json
│   └── *_seed*.{json,npy}           # Métricas de train/eval y tablas Q entrenadas (seed0..4 y seed42)
├── src/
│   ├── __init__.py
│   ├── discretizer.py       # Discretización uniforme del espacio continuo (x, v)
│   ├── epsilon_greedy.py    # Política ε-greedy con decaimiento lineal
│   ├── agents.py            # Clases RandomAgent, QLearning y DoubleQLearning
│   ├── train.py             # Script de entrenamiento
│   ├── evaluate.py          # Evaluación separada en modo voraz (ε = 0) y modo --render
│   ├── sweep.py             # Barrido en rejilla 2D de hiperparámetros
│   └── plot_results.py      # Regeneración de figuras y tablas desde disco sin reentrenar
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Hardware y entorno de ejecución

- **CPU:** Intel(R) Core(TM) 7 240H (10 núcleos, 16 procesadores lógicos, 2,50 GHz base, caché L3 de 24,0 MB)
- **RAM:** 32 GB
- **GPU:** Intel(R) Graphics integrada (no utilizada; todos los experimentos tabulares se ejecutaron en CPU)
- **Python:** 3.11

---

## Instalación

1. Clonar el repositorio y entrar en la carpeta:

```bash
git clone [https://github.com/pomaresmanu26/Trabajo_Final_IIA_Manuel_Pomares_UMH.git](https://github.com/pomaresmanu26/Trabajo_Final_IIA_Manuel_Pomares_UMH.git)
cd Trabajo_Final_IIA_Manuel_Pomares_UMH
```

2. Crear y activar un entorno limpio (ejemplo con **Conda**, como en las prácticas del curso):

```bash
conda create -n iia_test python=3.11
conda activate iia_test
pip install -r requirements.txt
```

*(Alternativa con **`venv`**: `python -m venv .venv`, activar con `.venv\Scripts\Activate.ps1` en PowerShell o `source .venv/bin/activate` en Linux/macOS, y ejecutar `pip install -r requirements.txt`.)*

---

## Reproducción de los experimentos

Todos los parámetros están definidos en `configs/*.yaml` (sin hiperparámetros fijos en el código) y las semillas se fijan explícitamente en `Gymnasium` y `NumPy`. Las evaluaciones usan semillas desplazadas (`eval_seed = seed + 10000`) en modo estrictamente voraz (`ε = 0`).

### 1. Regenerar únicamente las figuras y la tabla (sin reentrenar)

Los resultados crudos (`.json`) y tablas `Q` (`.npy`) ya están incluidos en `results/`. Para regenerar todas las salidas en `figures/` directamente desde disco:

```bash
python -m src.plot_results --config configs/final.yaml
```

*(Si se quiere regenerar únicamente el mapa de calor del barrido: `python -m src.plot_results --only-sweep`.)*

### 2. Reproducir el barrido de hiperparámetros (50 ejecuciones, ~15 min en CPU)

```bash
python -m src.sweep --config configs/sweep.yaml
```

- Genera las subcarpetas de ejecución y el resumen maestro `results/sweep/sweep_summary.json`.
- Configura 5 valores de `alpha` (`[0.05, 0.1, 0.2, 0.3, 0.5]`) × 5 tamaños de discretización (`[10, 15, 20, 25, 30]`) para `qlearning` y `double_qlearning` (`5 000` episodios, `seed=42`).

### 3. Reproducir el experimento final (5 semillas, ~8,2 min de entrenamiento en CPU)

Entrenamiento de los tres agentes (`seeds: [0, 1, 2, 3, 4]`, `alpha=0.2`, `bins=[25, 25]`, `10 000` episodios):

```bash
python -m src.train --config configs/final.yaml --agent random --all-seeds
python -m src.train --config configs/final.yaml --agent qlearning --all-seeds
python -m src.train --config configs/final.yaml --agent double_qlearning --all-seeds
```

Evaluación separada en modo voraz (`ε = 0`, 100 episodios no vistos por semilla):

```bash
python -m src.evaluate --config configs/final.yaml --agent random --all-seeds
python -m src.evaluate --config configs/final.yaml --agent qlearning --all-seeds
python -m src.evaluate --config configs/final.yaml --agent double_qlearning --all-seeds
```

Finalmente, regenerar todas las gráficas y tablas:

```bash
python -m src.plot_results --config configs/final.yaml
```

### 4. Reproducir la prueba inicial (`seed=42`, opcional)

```bash
python -m src.train --config configs/base.yaml --agent qlearning --seed 42
python -m src.evaluate --config configs/base.yaml --agent qlearning --seed 42
```

### 5. Demostración visual del agente entrenado

El flag `--render` abre la ventana de `MountainCar-v0` sin sobrescribir los ficheros `.json` de evaluación formal:

```bash
# Mejor semilla de Double Q-learning (semilla 1, retorno -131.13)
python -m src.evaluate --config configs/final.yaml --agent double_qlearning --seed 1 --eval-episodes 3 --render

# Mejor semilla de Q-learning (semilla 4, retorno -142.86)
python -m src.evaluate --config configs/final.yaml --agent qlearning --seed 4 --eval-episodes 3 --render
```

---

## Resumen de resultados finales (`n = 5` semillas)

| Método (n=5) | Retorno eval. (ε=0) | Éxito (%) | Pasos eval. | Ep. hasta ≥ -160 (media móvil 100) | Pasos hasta umbral | Tiempo train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random (baseline) | -200.00 ± 0.00 | 0.0 ± 0.0 | 200.0 ± 0.0 | No alcanzado (0/5) | — | 28.42 ± 0.38 |
| Q-learning | -165.21 ± 12.02 | 86.0 ± 15.0 | 165.2 ± 12.0 | 8523 ± 629 (5/5) | 1 662 391 | 33.52 ± 0.21 |
| Double Q-learning | -159.24 ± 19.33 | 77.4 ± 22.5 | 159.2 ± 19.3 | 8029 ± 271 (5/5) | 1 571 860 | 36.29 ± 3.54 |

*(Desviación típica poblacional entre semillas, `ddof=0` en NumPy. Tiempo total del barrido de 50 ejecuciones: 917,5 s / 15,29 min.)*

---

## Referencias principales

- van Hasselt, H. (2010). *Double Q-learning*. Advances in Neural Information Processing Systems (NeurIPS), 23, 2613–2621.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). *Q-learning*. Machine Learning, 8(3–4), 279–292.
