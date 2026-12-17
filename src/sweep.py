import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

#Importamos las funciones para evaluar y para entrenar, las usaremos para entrenar y probar con los hiperparámetros
from src.evaluate import evaluate_single_run
from src.train import load_config, train_single_run


def format_run_name(agent_name: str, alpha: float, bins_size: int) -> str:
    """
    Esta funcion poca cosa, simplemente para crear bien el nombre de la carpeta donde se guardaran los datos del barrido
    Guarda una carpeta con el nombre del agente y los valores de los hiperparametros, la tasa de aprendizaje y la discretización

    :param agent_name: Es el nombre del agente que ha generado la tabla Q con el barrido
    :param alpha: El parametro alpha en ese momento del barrido
    :param bins_size: El tamaño de la discretizacion
    :return: Nombre de la carpeta donde se guardan los datos.
    """
    alpha_tag = f"{alpha:.2f}".replace(".", "p")
    return f"{agent_name.lower()}_a{alpha_tag}_b{bins_size}"


def select_best_cell(mean_matrix: np.ndarray,success_matrix: np.ndarray,std_matrix: np.ndarray,alpha_values: list[float],bins_values: list[int],) -> dict:
    """
    Esta funcion lo que hace es devolver LA MEJOR COMBINACION de hiperparametros, basandose en todas las combinaciones posibles
    Que hace esto, lo que hace es recibir las medias, tasas de exito y desviaciones tipicas que han selido de entrenar y probar con cada combinacion de hiperparametros establecida
    De todas ellas busca, la que tenga el mayor retorno medio. Si hay un empate, entre ellas busca la que tenga mayor tasa de exito (de veces que se ha terminado)
    Y si aún asi empatan, elige la que tenga menor desviación típica

    :param mean_matrix: La matriz con todos los retornos medios
    :param success_matrix: La matriz con las tasas de exito
    :param std_matrix: La matriz con las desviaciones típicas, el ultimo desempate
    :param alpha_values: Los valores del hiperparametro alpha, tasa de aprendizaje
    :param bins_values: Los valores de la rejilla de la discretización.
    :return: La mejor combinación de parametros, en un diccionario
    """

    #Creamos las variables que guardarán los mejores valores hasta el momento, junto al valor de los hiperparametros, con las rubricas de arriba
    best_score: tuple[float, float, float] | None = None
    best_info: dict = {}

    """
    Ahora llegamos al bucle principal que elige entre todos las matrices, cual es la mejor
    Recorre todos los alphas y todos los valores de rejilla que le hemos puesto como hiperparametro, dandole a i y j el valor del indice y a alpha y bins_size el del hiperparámetro
    Para ellas, guarga una tupla con sus respectivos valores de media, tasa y desviacion tipica
    Comprueba si el nuevo a introducir es mayor que el mejor valor que ya hay, con la tupla que ademas da el orden de prioridad
    Cuando acaba devuelve el valor de lo mejor
    """
    for i, alpha in enumerate(alpha_values):
        for j, bins_size in enumerate(bins_values):
            score = (float(mean_matrix[i, j]),float(success_matrix[i, j]),-float(std_matrix[i, j]),)
            if best_score is None or score > best_score:
                best_score = score
                best_info = {"alpha": float(alpha),"bins": [int(bins_size), int(bins_size)],"mean_reward": float(mean_matrix[i, j]),"std_reward": float(std_matrix[i, j]),"success_rate_pct": float(success_matrix[i, j]),}
    return best_info


def run_sweep(sweep_config_path: str | Path, output_dir: Path) -> dict:
    """
    Es la funcion principal, la que ejecuta el barrido de hiperparametros completo.
    :param sweep_config_path: Recibe la ruta del archivo .yalm que tiene los hiperparametros del barrido y los agentes
    :param output_dir: La carpeta donde va a guardar los resultados
    :return: El diccionario completo de resultados
    """

    #Configura los hiperparametros, tanto los del barrido como los generales directamente del yalm (en el yalm pusimos que la base es el otro también)
    sweep_cfg = load_config(sweep_config_path)
    base_cfg = load_config(sweep_cfg["base_config"])

    #Coge la semilla del yalm, la semilla de los parametros
    #Guarda tambien los agentes y los hiperparámetros sobre los que hacer el barrido.
    seed = int(sweep_cfg["sweep_seed"])
    agents = [str(a).lower() for a in sweep_cfg["agents"]]
    alpha_values = [float(a) for a in sweep_cfg["alpha_values"]]
    bins_values = [int(b) for b in sweep_cfg["bins_values"]]

    #Crea la carpeta de results/sweep, con output_dir que es la carpeta que nosotros le damos
    output_dir.mkdir(parents=True, exist_ok=True)

    #Aquí comprueba el tamaño de la rejilla de hiperparametros, es decir, de cuanto será la matriz de cruces de los hiperparametros
    #Lo hace leyendo la longitud de los vectores que tiene para el barrido, el total, lo multiplica POR EL NUMERO DE AGENTES, ya que lo hara una vez por agente.
    n_alphas = len(alpha_values)
    n_bins = len(bins_values)
    total_runs = len(agents) * n_alphas * n_bins

    #Imprime un miniresumen del barrido antes de lanzarlo, con los agentes la semilla y los valores, asi como el total de ejecuciones, calculado con el numero de agentes
    print(
        f"\n[SWEEP] Agentes: {agents} | Semilla: {seed} | "
        f"alpha: {alpha_values} | bins: {bins_values} | "
        f"Total ejecuciones: {total_runs}",
        flush=True,
    )
    """
    Crea las matrices, realmente diccionarios que tendran matrices dentro
    Cada agente provado sera una clave, y el valor su matriz con las medias desviaciones etcetera, para cada conjunto de hiperparametros
    Son las que luego le damos a la primera funcion para que elija
    """
    mean_reward_matrices: dict[str, np.ndarray] = {}
    std_reward_matrices: dict[str, np.ndarray] = {}
    success_rate_matrices: dict[str, np.ndarray] = {}
    training_time_matrices: dict[str, np.ndarray] = {}#Guarda también el coste, el tiempo que tarda
    records: list[dict] = []#Aqui añadiremos diccionarios por cada ejecucion

    #Empezamos el contador para ver el tiempo y el numero de pasos que llevamos
    sweep_start = time.perf_counter()
    run_idx = 0

    """
    Es el bucle principal, el que guarda los valores de medias desviaciones y tal, el verdadero barrido de hiperparámetros.
    Lo que hace es recorriendo primero agente y luego combinaciones de hiperparametros, guardando esos valores con los que luego va a elegir la mejor combinación
    """
    for agent_name in agents:#Recorre primero los agentes que le hemos pasado
        #Crea para cada agente, sus matrices de media, desviacion y tal con el tamaño por el numero de hiperparametros del barrido
        mean_mat = np.zeros((n_alphas, n_bins), dtype=np.float64)
        std_mat = np.zeros((n_alphas, n_bins), dtype=np.float64)
        succ_mat = np.zeros((n_alphas, n_bins), dtype=np.float64)
        time_mat = np.zeros((n_alphas, n_bins), dtype=np.float64)

        #Vale ahora entonces recorre cada hiperparametro, cada tasa y cada tamaño de rejilla
        for i, alpha in enumerate(alpha_values):
            for j, bins_size in enumerate(bins_values):

                #Lo primero, suma 1 a los pasos y guarda el nombre donde saldran los resultados y el directorio completo
                run_idx += 1
                run_name = format_run_name(agent_name, alpha, bins_size)
                run_dir = output_dir / run_name

                #Copia profunda para no sobrescribir base_cfg ni sus listas entre iteraciones
                run_config = copy.deepcopy(base_cfg)
                run_config["alpha"] = alpha
                run_config["bins"] = [bins_size, bins_size]

                #Printea el paso del barrido en el que nos encontramos, diciendo cual de todo es, el nombre, el valor de los hiperparametros y tal
                print(
                    f"\n--- [SWEEP {run_idx}/{total_runs}] {run_name} "
                    f"(alpha={alpha}, bins=[{bins_size}, {bins_size}]) ---",
                    flush=True,
                )

                #Aqui viene lo gordo, hace el entreno y LO GUARDA. Como podemos ver, llama a la funcion que entrena, con la configuracion de siempre, pero hiperparametros cambiados
                train_res = train_single_run(agent_name=agent_name,config=run_config,seed=seed,output_dir=run_dir,)

                #Despues de entrenar, valida como siempre
                eval_res = evaluate_single_run(agent_name=agent_name,config=run_config,seed=seed,output_dir=run_dir,)

                #Por ultimo de la validacion coge las metricas que se calculan en la propia funcion y devuelve
                mean_mat[i, j] = float(eval_res["mean_reward"])
                std_mat[i, j] = float(eval_res["std_reward"])
                succ_mat[i, j] = float(eval_res["success_rate_pct"])
                time_mat[i, j] = float(train_res["training_time_sec"])

                #Las guarda en un resumen que luego guarda como csv
                records.append(
                    {
                        "agent": agent_name,
                        "run_name": run_name,
                        "run_dir": str(run_dir),
                        "seed": seed,
                        "alpha": alpha,
                        "bins": [bins_size, bins_size],
                        "mean_reward": float(eval_res["mean_reward"]),
                        "std_reward": float(eval_res["std_reward"]),
                        "mean_length": float(eval_res["mean_length"]),
                        "std_length": float(eval_res["std_length"]),
                        "success_rate_pct": float(eval_res["success_rate_pct"]),
                        "training_time_sec": float(train_res["training_time_sec"]),
                        "total_steps": int(train_res["total_steps"]),
                    }
                )

                #Para el cronometro, calcula la media por ejecucion e imprime el final el progreso
                elapsed = time.perf_counter() - sweep_start
                avg_per_run = elapsed / run_idx
                eta = avg_per_run * (total_runs - run_idx)
                print(
                    f"[PROGRESS] {run_idx}/{total_runs} | "
                    f"Transcurrido: {elapsed:.1f} s | ETA aprox.: {eta:.1f} s",
                    flush=True,
                )

        #Cuando termina las 25 iteraciones, guarda en la global. Luego siguiente agente
        mean_reward_matrices[agent_name] = mean_mat
        std_reward_matrices[agent_name] = std_mat
        success_rate_matrices[agent_name] = succ_mat
        training_time_matrices[agent_name] = time_mat

    #Calcula tiempo total, parando el crono global contando las 50 ejecuciones.
    total_sweep_time = float(time.perf_counter() - sweep_start)

    #Para cada agente, llama a la funcion que elije la mejor combinacion y la guarda en el diccionario.
    #Recordemos la función bebe de las matrices de combinaciones y de los valores de los hiperparámetros
    best_per_agent = {
        agent: select_best_cell(mean_reward_matrices[agent],success_rate_matrices[agent],std_reward_matrices[agent],alpha_values,bins_values,)
        for agent in agents
    }

    #Vale esto es interesanto porque lo que hace es una media entre las matrices de los agentes osea unifica la matriz de medias, de tasas y de desviaciones en una sola
    #Para cada una pues tendra los 2 agentes y pues saldra la media entre el valor de la matriz de una y la otra, donde coinciden en bins y alphas
    shared_mean = np.mean([mean_reward_matrices[a] for a in agents], axis=0)
    shared_success = np.mean([success_rate_matrices[a] for a in agents], axis=0)
    shared_std = np.mean([std_reward_matrices[a] for a in agents], axis=0)

    #Elige ahora la mejor matriz compartida
    best_shared = select_best_cell(shared_mean, shared_success, shared_std, alpha_values, bins_values)

    #Por ultimo guarda TODOS los metadatos, osea las variables para pasarlas al csv abajo
    summary = {
        "sweep_config": sweep_cfg, #El yalm que usamos aqui
        "base_config": base_cfg, #El yalm de la base
        "seed": seed, #La semilla con la que hicimos el barrido
        "agents": agents, #Los agentes implicados
        "alpha_values": alpha_values, #Los valores barridos de alpha
        "bins_values": bins_values, #Los valores de la rejilla como va cambiando
        "total_sweep_time_sec": total_sweep_time, #El tiempo total del barrido
        "best_per_agent": best_per_agent, #El mejor elegido por agente
        "best_shared": best_shared, #El mejor en general
        "matrices": {
            agent: {#Un resumen por agente de las metricas, hecho para todo
                "mean_reward": mean_reward_matrices[agent].tolist(),
                "std_reward": std_reward_matrices[agent].tolist(),
                "success_rate_pct": success_rate_matrices[agent].tolist(),
                "training_time_sec": training_time_matrices[agent].tolist(),
            }
            for agent in agents
        },
        "records": records,
    }

    #Y ahora lo guarda en csv, para que se quede todo ahi, en la carpeta que le decimos
    summary_path = output_dir / "sweep_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    #Por ultimo un resumen del barrido
    print("\n================ RESUMEN DEL BARRIDO ================", flush=True)
    print(f"Tiempo total: {total_sweep_time:.1f} s ({total_sweep_time / 60.0:.2f} min)", flush=True)
    for agent, info in best_per_agent.items():
        print(
            f"  Mejor {agent:17s}: alpha={info['alpha']}, bins={info['bins']} -> "
            f"Retorno: {info['mean_reward']:.2f} ± {info['std_reward']:.2f} | "
            f"Éxito: {info['success_rate_pct']:.1f}%",
            flush=True,
        )
    print(
        f"  Mejor compartida       : alpha={best_shared['alpha']}, bins={best_shared['bins']} -> "
        f"Retorno medio agentes: {best_shared['mean_reward']:.2f} | "
        f"Éxito medio: {best_shared['success_rate_pct']:.1f}%",
        flush=True,
    )
    print(f"Resumen guardado en: {summary_path}", flush=True)

    return summary


#El parser, y el main, lo de siempre
def parse_args() -> argparse.Namespace:
    """Define los argumentos de línea de comandos para el barrido."""
    parser = argparse.ArgumentParser(description="Barrido de hiperparámetros 2D (alpha x bins) en MountainCar-v0.")
    parser.add_argument("--config",type=str,default="configs/sweep.yaml",help="Ruta al YAML de configuración del barrido.",)
    parser.add_argument("--output-dir",type=str,default="results/sweep",help="Carpeta donde guardar los resultados crudos y el resumen del barrido.",)
    return parser.parse_args()


def main() -> None:
    """Punto de entrada del script de barrido."""
    args = parse_args()
    run_sweep(sweep_config_path=args.config, output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()