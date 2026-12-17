import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.train import load_config

#Fijamos el orden de los agentes, para que en las leyendas cuando salgan siempre lleven ese orden
AGENT_ORDER = ["random", "qlearning", "double_qlearning"]

#Definimos tambien los estilos que tendra cada agente cuando se ploteen sus figuras
AGENT_STYLES = {
    "random": {
        "label": "Random (baseline)",#El nombre, la etiqueta que es el nombre del agente
        "color": "#6B7280",#El color que representa a dicho agente (gris)
        "linestyle": "--",#El tipo de lineas
    },
    "qlearning": {
        "label": "Q-learning",#El nombre, la etiqueta que es el nombre del agente
        "color": "#2563EB",#El color que representa a dicho agente (azul)
        "linestyle": "-",#El tipo de lineas
    },
    "double_qlearning": {
        "label": "Double Q-learning",#El nombre, la etiqueta que es el nombre del agente
        "color": "#D97706",#El color que representa a dicho agente (ámbar)
        "linestyle": "-",#El tipo de lineas
    },
}


def load_json(path: str | Path) -> dict:
    """
    Carga un fichero JSON de resultados crudos en disco.
    Lo devuelve directamente como un diccionario, sirve para los que hemos ido guardando
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """
    Lo que hace esto es segun las ventanas que le pidamos calcula el retorno medio con media movil para que salga mejor
    Esto lo hacemos porque si ponemos el retorno tal cual, y como cambia mucho pues ira dando botes. Por eso las medias

    :param values: Los valores del retorno
    :param window: El numero de ventanas donde calculamos media
    :return: El array con las medias dinamicas
    """
    arr = np.asarray(values, dtype=np.float64)
    if window <= 1:
        return arr#1 ventana array tal cual
    if window > arr.size:
        raise ValueError(
            f"La ventana de suavizado ({window}) es mayor que el número de episodios ({arr.size})."
        )
    kernel = np.ones(window, dtype=np.float64) / float(window) #Vale esto lo que hace es crear window 1 y lo divide entre window tambíen.
    #Luego estas seran la cantidad de medias que saldran y se van calculando tal que cogiendo las mas cercanas a cada una
    return np.convolve(arr, kernel, mode="valid")

def plot_learning_curves(results_dir: Path,seeds: list[int],output_path: Path,smooth_window: int = 100,) -> Path:
    """
    Es la funcion para plotear las lineas de aprendizaje de los entrenamientos.
    Va cogiendo la media del retorno de cada episodio y la plotea, y ve como va cambiando

    :param results_dir: Es el directorio, o carpeta donde estan entrenados los agentes que necesitamos
    :param seeds: Son las semillas con las que se han entrenado
    :param output_path: Donde se tiene que guardar el plot
    :param smooth_window: El tamaño de las medias moviles
    :return: Devuelve donde se guardan las figuras
    """

    #Comprueba que la lista de semillas no sea vacia, y que minimo lo de las medias moviles valga 1
    if not seeds:
        raise ValueError("La lista 'seeds' no puede estar vacía.")
    if smooth_window < 1:
        raise ValueError("'smooth_window' debe ser >= 1.")

    #Crea la carpeta si no existe, donde queremos guardar todo esto
    output_path.parent.mkdir(parents=True, exist_ok=True)

    #Vale primero genera el lienzo con matplotlib donde luego ira la figura
    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    #Aqui ponemos que si solo hay una semilla diga semilla y no semillas
    seed_word = "semilla" if len(seeds) == 1 else "semillas"

    expected_episodes: int | None = None

    """
    Vale ahora viene el bucle. Lo que hace es que para cada agente genera una lista donde guardara las medias dinamicas
    Luego dentro de cada agente, para cada semilla busca el archivo del train de esa semilla y si lo encuentra saca los retornos
    Luego añade los retornos con la media hecha a la lista y finalmente plotea
    """
    for agent_name in AGENT_ORDER:
        smoothed_runs: list[np.ndarray] = []#Lista de las medias dinamicas

        for seed in seeds:
            train_path = results_dir / f"{agent_name}_seed{seed}_train.json" #Comprueba el path, por el nombre de la semilla y agente
            if not train_path.exists():#Si no existe pa tu casa
                raise FileNotFoundError(
                    f"No se encontró {train_path}. "
                    "Ejecuta primero src.train para ese agente y semilla."
                )
            data = load_json(train_path)#Si existe lo lee. Se guarda los returnos
            rewards = np.asarray(data["episode_rewards"], dtype=np.float64)

            if expected_episodes is None:
                expected_episodes = int(rewards.size)#Le da a episodios esperados el tamaño de los retornos
            elif int(rewards.size) != expected_episodes:#Si no lo caga todo
                raise ValueError(
                    f"Número de episodios incoherente en {train_path}: "
                    f"{rewards.size} frente a {expected_episodes}."
                )

            smoothed_runs.append(moving_average(rewards, smooth_window))#Aqui aplica la media suavizada con el numero de ventanas que le dijimos

        #Vale aqui apila todas las curvas del mismo agente, es decir, las de todas las semillas
        curves = np.vstack(smoothed_runs)

        #Promedia a lo largo de las semillas, calcula la desviiacion tipica también
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        x_episodes = np.arange(smooth_window, smooth_window + mean_curve.size)

        #Saca el estilo de lo que habiamos definido al principio segun el agente.
        style = AGENT_STYLES[agent_name]
        label = f"{style['label']} (n={len(seeds)} {seed_word})"

        #A ploteaaaar
        ax.plot(
            x_episodes,
            mean_curve,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
        )

        #Con esto rellenamos el area entre la curva de la media y las desviaciones tipicas, para que quede bonito
        ax.fill_between(
            x_episodes,
            mean_curve - std_curve,
            mean_curve + std_curve,
            color=style["color"],
            alpha=0.18,
        )

    #Para acabar los titulos y las etiquetas
    ax.set_title(
        "Curvas de aprendizaje en MountainCar-v0\n"
        f"(media móvil de {smooth_window} episodios; banda: ±1 desv. típica)"
    )
    ax.set_xlabel("Episodio de entrenamiento")
    ax.set_ylabel("Retorno por episodio (suma de recompensas)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Curvas de aprendizaje guardadas en: {output_path}")
    return output_path

def plot_sweep_heatmaps(sweep_summary_path: Path,output_path: Path,) -> Path:
    """
    Es la funcion que plotea un mapa de calor basandose en las iteraciones del barrido de hiperparametros
    Muestra entonces las relaciones entre los agentes y sus hiperparametros

    :param sweep_summary_path: La carpeta donde se encuentra el resumen del barrido
    :param output_path: Es donde vamos a guardar nosotros la figura
    :return:
    """
    from matplotlib.patches import Rectangle

    #Comprueba que haya resumen del barrido
    if not sweep_summary_path.exists():
        raise FileNotFoundError(f"No se encontró el resumen del barrido: {sweep_summary_path}")

    #Lee el resumen, recordemos, lo creabamos despues de todo el largo barrido de hiperparametros al final
    summary = load_json(sweep_summary_path)

    #Guardamos los agentes que intervienen, y los valores de los hiperparametros que se barren
    agents: list[str] = summary["agents"]
    alpha_values = [float(a) for a in summary["alpha_values"]]
    bins_values = [int(b) for b in summary["bins_values"]]

    #Luego importante las matrices, que realmente son lo que cuentan lo que ha hecho cada valor
    matrices = summary["matrices"]

    #Y tambien la mejor elección por agente, guarfamos la seed y el total de episodios
    best_per_agent = summary.get("best_per_agent", {})
    seed = summary.get("seed", "?")
    total_episodes = summary.get("base_config", {}).get("total_episodes", "?")

    # Escala de color común para que ambos mapas sean directamente comparables
    all_means = np.stack(
        [np.asarray(matrices[a]["mean_reward"], dtype=np.float64) for a in agents],
        axis=0,
    )

    #Calcula minimos globales para asegurar la escala de color
    vmin = float(np.min(all_means))
    vmax = float(np.max(all_means))
    mid = 0.5 * (vmin + vmax)

    #Crea la carpeta si no esta
    output_path.parent.mkdir(parents=True, exist_ok=True)

    #Genera los marcos, con ancho proporcional al numero de agentes y con eje compartido
    fig, axes_raw = plt.subplots(1,len(agents),figsize=(6.2 * len(agents) + 0.8, 5.2),sharey=True,layout="constrained",)
    axes = np.atleast_1d(axes_raw)#Comprueba si es barrido de un solo agente

    im = None
    """
    Vale ahora aqui empieza el bucle que realmente importa y es donde crea las figuras. Recorre agente y su nombre
    Carga la matriz de medias y de tasas de exito, de 5x5, las matrices que controlan segun el valor de los hiperparametros
    """
    for idx, (ax, agent_name) in enumerate(zip(axes, agents)):
        mean_mat = np.asarray(matrices[agent_name]["mean_reward"], dtype=np.float64)
        succ_mat = np.asarray(matrices[agent_name]["success_rate_pct"], dtype=np.float64)

        #Dibuja la matriz en el mapa de calor
        im = ax.imshow(
            mean_mat,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            origin="upper",
        )

        #Entramos en otro bucle, ahora recorremos los hiperparametros
        for i in range(len(alpha_values)):
            for j in range(len(bins_values)):

                #Extrae la media y el retorno, para esos valores concretos, expresados en indice del hiperparametro
                val = mean_mat[i, j]
                succ = succ_mat[i, j]
                text_color = "white" if val < mid else "black"

                #Escribe el texto
                ax.text(
                    j,
                    i,
                    f"{val:.1f}\n({succ:.0f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.5,
                    fontweight="medium",
                )

        # Resaltar la mejor celda individual seleccionada por select_best_cell
        best_info = best_per_agent.get(agent_name)
        if best_info:
            #Busca donde esta la mejor celda, entre alpha y bins y pues la resalta de color rojo para que se vea
            best_i = int(np.argmin(np.abs(np.array(alpha_values) - float(best_info["alpha"]))))
            best_b = int(best_info["bins"][0])
            if best_b in bins_values:
                best_j = bins_values.index(best_b)
                ax.add_patch(
                    Rectangle(
                        (best_j - 0.5, best_i - 0.5),
                        1.0,
                        1.0,
                        fill=False,
                        edgecolor="#DC2626",
                        linewidth=2.5,
                    )
                )

        #Busca el nombre del agente en los estilos, marca el titulo y todo el rollo
        style = AGENT_STYLES.get(agent_name, {"label": agent_name})
        ax.set_title(style["label"], fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(bins_values)))
        ax.set_xticklabels([f"{b}×{b}" for b in bins_values])
        ax.set_xlabel("Discretización (bins: posición × velocidad)")
        if idx == 0:
            ax.set_yticks(range(len(alpha_values)))
            ax.set_yticklabels([f"{a:g}" for a in alpha_values])
            ax.set_ylabel("Tasa de aprendizaje (α)")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.tolist(), fraction=0.046, pad=0.03)
        cbar.set_label("Retorno medio de evaluación (ε = 0)")

    #Le pone subtitulos, guarda todo y devuelve la ruta
    fig.suptitle(
        f"Barrido de hiperparámetros en MountainCar-v0 (semilla={seed}, {total_episodes} ep.)\n"
        "Cada celda: retorno medio (éxito %) · Borde rojo: mejor celda individual",
        fontsize=12.5,
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Mapas de calor del barrido guardados en: {output_path}")
    return output_path


def build_and_save_summary_table(results_dir: Path,seeds: list[int],output_dir: Path,smooth_window: int = 100,reward_threshold: float = -160.0,) -> list[dict]:
    """
    Es la que genera la tabla con las metricas de evaluacion de cada metodo, leyendo los resultados.

    :param results_dir: Carpeta con los ficheros de entreno y evaluación
    :param seeds: Las semillas
    :param output_dir: Donde se guarda
    :param smooth_window: Para hacer medias moviles
    :param reward_threshold: Umbral de retorno para considerar que el agente ya domina
    :return:
    """

    #Si no hay semillas no podemos sacar conclusiones (ni leer nada)
    if not seeds:
        raise ValueError("La lista 'seeds' no puede estar vacía.")

    #Se crea la carpeta si no esta
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    #Comprueba el bucle, para cada agente va a sacar las metricas
    for agent_name in AGENT_ORDER:
        #Empieza creando las listas donde después van las métricas
        eval_means: list[float] = []
        eval_successes: list[float] = []
        eval_lengths: list[float] = []
        train_times: list[float] = []
        train_steps_list: list[int] = []
        eps_to_thr: list[int] = []
        steps_to_thr: list[int] = []

        #Recorre cada semilla del experimento final, usando la semilla para el nombre y el agente
        for seed in seeds:
            train_path = results_dir / f"{agent_name}_seed{seed}_train.json"
            eval_path = results_dir / f"{agent_name}_seed{seed}_eval.json"
            if not train_path.exists():
                raise FileNotFoundError(f"Falta archivo de entrenamiento: {train_path}")
            if not eval_path.exists():
                raise FileNotFoundError(f"Falta archivo de evaluación: {eval_path}")

            #Guarda los datos de entreno y evaluacion
            train_data = load_json(train_path)
            eval_data = load_json(eval_path)

            #Vale añade a las listas las metricas que le toca a cada una
            eval_means.append(float(eval_data["mean_reward"])) #La media de las recompensas
            eval_successes.append(float(eval_data["success_rate_pct"])) #Las tasas de completado
            eval_lengths.append(float(eval_data["mean_length"])) #La longitud media del episodio
            train_times.append(float(train_data["training_time_sec"])) #El tiempo de entreno
            train_steps_list.append(int(train_data["total_steps"])) #El numero de pasos

            #Extrae la longitud de los episodios y las recompensas, lo guarde en un array simple (1 dimension)
            ep_rewards = np.asarray(train_data["episode_rewards"], dtype=np.float64)
            ep_lengths = np.asarray(train_data["episode_lengths"], dtype=np.int64)

            #Usa la funcion de las medias moviles con las recompensas
            smoothed = moving_average(ep_rewards, smooth_window)

            #Busca donde la recompensa mejora al umbral
            hits = np.where(smoothed >= reward_threshold)[0]
            if hits.size > 0:
                #Guarda cuantos episodios tardo la semilla en superar el umbral
                first_ep = int(hits[0] + smooth_window)
                eps_to_thr.append(first_ep)
                steps_to_thr.append(int(np.sum(ep_lengths[:first_ep])))

        #Guarda TODAS las metricas para luego exportarlas
        row = {
            "agent": agent_name,
            "label": AGENT_STYLES[agent_name]["label"],
            "n_seeds": len(seeds),
            "eval_reward_mean": float(np.mean(eval_means)),
            "eval_reward_std": float(np.std(eval_means)),
            "success_rate_mean": float(np.mean(eval_successes)),
            "success_rate_std": float(np.std(eval_successes)),
            "eval_length_mean": float(np.mean(eval_lengths)),
            "eval_length_std": float(np.std(eval_lengths)),
            "seeds_reaching_threshold": f"{len(eps_to_thr)}/{len(seeds)}",
            "ep_to_threshold_mean": float(np.mean(eps_to_thr)) if eps_to_thr else None,
            "ep_to_threshold_std": float(np.std(eps_to_thr)) if eps_to_thr else None,
            "steps_to_threshold_mean": float(np.mean(steps_to_thr)) if steps_to_thr else None,
            "train_time_mean_sec": float(np.mean(train_times)),
            "train_time_std_sec": float(np.std(train_times)),
            "train_total_steps_mean": float(np.mean(train_steps_list)),
        }
        rows.append(row)

    #Guarda CSV para hoja de cálculo o análisis posterior
    csv_path = output_dir / "summary_table.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    #Guarda tabla Markdown lista para pegar o pasar a LaTeX en la memoria
    md_lines = [
        (
            f"| Método (n={len(seeds)}) | Retorno eval. (ε=0) | Éxito (%) | "
            f"Pasos eval. | Ep. hasta ≥ {reward_threshold:.0f} "
            f"(media móvil {smooth_window}) | Pasos hasta umbral | Tiempo train (s) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        if r["ep_to_threshold_mean"] is not None:
            ep_str = (
                f"{r['ep_to_threshold_mean']:.0f} ± {r['ep_to_threshold_std']:.0f} "
                f"({r['seeds_reaching_threshold']})"
            )
            st_str = f"{r['steps_to_threshold_mean']:,.0f}".replace(",", " ")
        else:
            ep_str = f"No alcanzado ({r['seeds_reaching_threshold']})"
            st_str = "—"

        md_lines.append(
            f"| {r['label']} "
            f"| {r['eval_reward_mean']:.2f} ± {r['eval_reward_std']:.2f} "
            f"| {r['success_rate_mean']:.1f} ± {r['success_rate_std']:.1f} "
            f"| {r['eval_length_mean']:.1f} ± {r['eval_length_std']:.1f} "
            f"| {ep_str} "
            f"| {st_str} "
            f"| {r['train_time_mean_sec']:.2f} ± {r['train_time_std_sec']:.2f} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    md_path = output_dir / "summary_table.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[TABLE] Tabla resumen guardada en: {csv_path} y {md_path}\n")
    print(md_text)
    return rows

def plot_value_and_policy_maps(config: dict,results_dir: Path,seeds: list[int],output_path: Path,) -> Path:
    """


    :param config:
    :param results_dir:
    :param seeds:
    :param output_path:
    :return:
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    #Lee los agentes tabulares, en mi caso todos
    tabular_agents = ["qlearning", "double_qlearning"]

    # Leer límites físicos reales y posición de meta desde Gymnasium (sin valores a mano)
    env = gym.make(config["env_id"])
    low = env.observation_space.low
    high = env.observation_space.high
    goal_pos = float(getattr(env.unwrapped, "goal_position", 0.5))
    env.close()
    extent = [float(low[0]), float(high[0]), float(low[1]), float(high[1])]

    selected_data: dict[str, tuple[int, float, np.ndarray, np.ndarray]] = {}
    all_v_vals: list[np.ndarray] = []

    for agent_name in tabular_agents:
        # Elegir la mejor semilla según evaluación voraz (desempate: éxito y -desv. típica)
        best_score: tuple[float, float, float] | None = None
        best_seed = seeds[0]
        best_mean = 0.0

        for seed in seeds:
            eval_path = results_dir / f"{agent_name}_seed{seed}_eval.json"
            if not eval_path.exists():
                raise FileNotFoundError(f"Falta archivo de evaluación: {eval_path}")
            ev = load_json(eval_path)
            score = (
                float(ev["mean_reward"]),
                float(ev["success_rate_pct"]),
                -float(ev["std_reward"]),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_seed = seed
                best_mean = float(ev["mean_reward"])

        model_path = results_dir / f"{agent_name}_seed{best_seed}.npy"
        if not model_path.exists():
            raise FileNotFoundError(f"No se encontró el modelo entrenado: {model_path}")

        raw_q = np.load(model_path)
        # DoubleQLearning guarda (2, bins_pos, bins_vel, n_actions) -> promediar Q_A y Q_B
        q_table = 0.5 * (raw_q[0] + raw_q[1]) if raw_q.ndim == 4 else raw_q

        # En MountainCar todas las recompensas son -1: [0, 0, 0] identifica celdas no visitadas
        unvisited = np.all(q_table == 0.0, axis=2)
        v_map = np.where(unvisited, np.nan, np.max(q_table, axis=2))
        pi_map = np.where(unvisited, np.nan, np.argmax(q_table, axis=2).astype(np.float64))

        selected_data[agent_name] = (best_seed, best_mean, v_map, pi_map)
        finite_v = v_map[np.isfinite(v_map)]
        if finite_v.size > 0:
            all_v_vals.append(finite_v)

    if all_v_vals:
        concat_v = np.concatenate(all_v_vals)
        vmin, vmax = float(np.min(concat_v)), float(np.max(concat_v))
    else:
        vmin, vmax = -200.0, 0.0

    # Paleta para V(s) y paleta discreta para las 3 acciones (gris claro = no visitado)
    v_cmap = plt.get_cmap("viridis").copy()
    v_cmap.set_bad("#E5E7EB")

    pi_cmap = ListedColormap(["#2563EB", "#9CA3AF", "#D97706"])
    pi_cmap.set_bad("#F3F4F6")
    pi_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], pi_cmap.N)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), sharex=True, sharey=True, layout="constrained")

    im_v = None
    for row_idx, agent_name in enumerate(tabular_agents):
        best_seed, best_mean, v_map, pi_map = selected_data[agent_name]
        label = AGENT_STYLES[agent_name]["label"]

        ax_v = axes[row_idx, 0]
        ax_p = axes[row_idx, 1]

        # Transponer (.T) para poner posición en el eje X y velocidad en el eje Y
        im_v = ax_v.imshow(
            v_map.T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=v_cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax_p.imshow(
            pi_map.T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=pi_cmap,
            norm=pi_norm,
        )

        for ax in (ax_v, ax_p):
            ax.axvline(goal_pos, color="#DC2626", linestyle="--", linewidth=1.4, label="Meta (x=0.5)")
            if row_idx == 1:
                ax.set_xlabel("Posición x")

        ax_v.set_ylabel(f"{label}\nVelocidad v")
        ax_v.set_title(f"V(s) = maxₐ Q(s, a) · semilla {best_seed} ({best_mean:.1f})")
        ax_p.set_title(f"Política voraz π(s) · semilla {best_seed} ({best_mean:.1f})")

    if im_v is not None:
        cbar = fig.colorbar(im_v, ax=axes[:, 0].tolist(), fraction=0.046, pad=0.03)
        cbar.set_label("Valor estimado V(s)")

    legend_handles = [
        Patch(facecolor="#2563EB", label="0: Empujar izquierda"),
        Patch(facecolor="#9CA3AF", label="1: Sin empuje"),
        Patch(facecolor="#D97706", label="2: Empujar derecha"),
        Patch(facecolor="#F3F4F6", edgecolor="#9CA3AF", label="No visitado"),
    ]
    axes[0, 1].legend(handles=legend_handles, loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Mapa de valores V(s) y política aprendida π(s) en MountainCar-v0\n"
        "(espacio de fases posición × velocidad · línea roja discontinua: meta x = 0.5)",
        fontsize=12.5,
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Mapas de V(s) y política guardados en: {output_path}")
    return output_path

def parse_args() -> argparse.Namespace:
    """
    Define los argumentos de línea de comandos para regenerar todas las figuras y tablas.
    """

    parser = argparse.ArgumentParser(description="Genera las figuras y tablas obligatorias en MountainCar-v0.")
    parser.add_argument("--config",type=str,default="configs/base.yaml",help="Ruta al YAML del experimento final (para leer env_id y seeds).",)
    parser.add_argument("--results-dir",type=str,default="results",help="Carpeta con los *_train.json, *_eval.json y *.npy finales.",)
    parser.add_argument("--sweep-summary",type=str,default="results/sweep/sweep_summary.json",help="Ruta al sweep_summary.json generado por src.sweep.",)
    parser.add_argument("--figures-dir",type=str,default="figures",help="Carpeta de salida para figuras PNG y tabla CSV/MD.",)
    parser.add_argument("--smooth-window",type=int,default=100,help="Tamaño de ventana de la media móvil (curvas y eficiencia de muestras).",)
    parser.add_argument("--reward-threshold",type=float,default=-160.0,help="Umbral de retorno medio para la métrica de eficiencia de muestras.",)
    parser.add_argument("--only-sweep",action="store_true",help="Genera únicamente los mapas de calor del barrido (útil antes de las 5 semillas).",)
    return parser.parse_args()


def main() -> None:
    """Punto de entrada: regenera todos los entregables visuales desde disco."""
    args = parse_args()
    figures_dir = Path(args.figures_dir)
    sweep_summary_path = Path(args.sweep_summary)

    # Figura 2 (barrido): se genera siempre si existe el fichero o si se pide --only-sweep
    if args.only_sweep or sweep_summary_path.exists():
        plot_sweep_heatmaps(
            sweep_summary_path=sweep_summary_path,
            output_path=figures_dir / "sweep_heatmaps.png",
        )
    else:
        print(f"[AVISO] No se encontró {sweep_summary_path}; se omite sweep_heatmaps.png.")

    if args.only_sweep:
        return

    config = load_config(args.config)
    results_dir = Path(args.results_dir)
    seeds = [int(s) for s in config["seeds"]]

    plot_learning_curves(results_dir=results_dir,seeds=seeds,output_path=figures_dir / "learning_curves.png",smooth_window=args.smooth_window,)
    build_and_save_summary_table(results_dir=results_dir,seeds=seeds,output_dir=figures_dir,smooth_window=args.smooth_window,reward_threshold=args.reward_threshold,)
    plot_value_and_policy_maps(config=config,results_dir=results_dir,seeds=seeds,output_path=figures_dir / "value_and_policy_maps.png",)


if __name__ == "__main__":
    main()