import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.discretizer import StateDiscretizer
from src.train import create_agent, load_config#Importamos creacion del agente y la lectura del yalm porque es la misma


def evaluate_single_run(agent_name: str,config: dict,seed: int,output_dir: Path,model_path: str | None = None,eval_episodes: int | None = None,render: bool = False,) -> dict:
    """
    En este caso la funcion lo que hace es simplemente evaluar un agente que ya ha sido entrenado, que ya tiene su tabla Q.
    Aqui no hay epsilon, NO HACE FALTA, solo se explora con el agente que ya hay creado.
    Luego igual para un numero de episodios de evaluacion simplemente aplicamos los agentes con lo ya sabido, les hacemos explotar su tabla Q hasta el cansancio

    :param agent_name: Leemos el nombre del agente que va a explotar
    :param config: Los hiperparametros, los del yalm
    :param seed: La semilla con la que se va a hacer la explotación en concreto
    :param output_dir: El directorio donde se guardaran archivos de salida
    :param model_path: La ruta al archivo .npy
    :param eval_episodes: El numero de episodios de evaluación
    :param render: Muestra el entorno en pantalla si le ponemos human, para que se vea si queremos como va entrenando
    :return:
    """

    #Bien pues lo primero se guarda el nombre del agente (en minuscula y asi evita errores)
    name = agent_name.lower()

    #Luego el numero de episodios, que si el que le da no viene bien pues usa el del .yalm
    n_episodes = int(eval_episodes if eval_episodes is not None else config["eval_episodes"])

    """
    Semilla desplazada respecto al entrenamiento: episodios no vistos,pero reproducibles e idénticos para todos los agentes de una misma semilla.
    ESTO ES SUPEEEEEEEEEEEEEEEEEEEEER IMPORTANTE
    Si usamos la misma semilla que usamos para entrenar los datos, no estariamos cumpliendo el principio principal de separar TRAIN Y TEST
    El objetivo principal de esta funcion y de la evaluacion es contrastar los agentes que han sido entrenados con un conjunto de datos, con otro conjunto de datos
    Si los evaluamos con los mismos datos pues saldrá bien seguro, porque pues son los datos que LO HAN ENTRENADO
    """
    eval_seed = int(seed) + 10000#Camiamos la semilla
    rng = np.random.default_rng(eval_seed)#La guardamos

    #Creamos el entorno, como poniamos arriba, aqui por si queremos ver como va entrenando
    render_mode = "human" if render else None
    env = gym.make(config["env_id"], render_mode=render_mode)#Creamos entorno igual que en train, con el nombre del entorno que esta en los hiperparametros
    env.action_space.seed(eval_seed)

    #Bien esto es igual que en train, instanciamos el discretizador para luego cambiar los estados continuos del entorno al discreto
    bins = tuple(int(b) for b in config["bins"])
    discretizer = StateDiscretizer(
        low=env.observation_space.low,
        high=env.observation_space.high,
        bins=bins,
    )

    #Leemos el numero de acciones,creamos el agente con el nombre
    n_actions = int(env.action_space.n)
    agent = create_agent(name, config, n_actions, rng)

    """
    Vale aqui con el nombre que le hemos metido de la tabla Q, y el output_dir directorio donde esta todo leemos la tabla Q
    Ojo, tiene que encontrar la tabla Q con la semilla que tu le has dicho, tiene que venir ENTRENADA DE ANTES, si no pues no va.
    Esta parte recordemos que es la evaluacion, el entreno tendrá que venir hecho de casa.
    """
    resolved_model_path: str | None = None
    if name != "random":
        path_obj = Path(model_path) if model_path is not None else (output_dir / f"{name}_seed{seed}.npy")
        if not path_obj.exists():
            env.close()
            raise FileNotFoundError(
                f"No se encontró el modelo entrenado: {path_obj}. "
                "Ejecuta primero src.train para esa semilla."
            )
        agent.read_q_table(str(path_obj))
        resolved_model_path = str(path_obj)

    #Las listas donde guardaremos las vainas
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    episode_successes: list[int] = []

    #Un resumen primero de lo que se va a hacer
    print(
        f"\n[EVAL] Agente: {name} | Semilla train: {seed} (eval_seed={eval_seed}) | "
        f"Episodios: {n_episodes} | epsilon=0.0",
        flush=True,
    )

    """
    Vale entonces comienza el bucle, por el numero de episodios que tengamos pues los hacemos todos con un for
    En cada episodio, explotamos la tabla Q aprendida con probabilidad 1, aqui ya no hay entreno, solo comprobar lo aprendido
    """
    for episode in range(n_episodes):
        if episode == 0:
            state, _ = env.reset(seed=eval_seed)
        else:
            state, _ = env.reset()

        #Discretizamos el estado
        state_d = discretizer.discretize_state(state)
        total_reward = 0.0
        steps = 0

        while True:
            # Si añadimos epsilon 0, el agente comprobara la probabilidad de explorar verá que es 0 y directamente pues explota
            action = agent.select_action(state_d, epsilon=0.0)

            #Guardamos el estado, la recompensa y si ha acabado
            next_state, reward, terminated, truncated, _ = env.step(action)

            #Sumamos a las metricas generales
            total_reward += float(reward)
            steps += 1
            state_d = discretizer.discretize_state(next_state)

            #Si acaba o llega al maximo de pasos, corta
            if terminated or truncated:
                break

        #Guarda los valores
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        episode_successes.append(int(terminated))

    #Cierra el entorno
    env.close()

    """
    Bien ahora vamos a calcular las metricas de la evaluación, que es realmente lo que pide, es realmente evaluar
    Guardamos la media de las recompensa por episodio, la desviacion tipica, la longitud media (en este caso sera igual que la media)
    Luego eso es lo que buscamos, ver el agente que maximiza eso, y estas metricas son las que nos sirven de verdad para comparar
    """
    mean_reward = float(np.mean(episode_rewards))
    std_reward = float(np.std(episode_rewards))
    mean_length = float(np.mean(episode_lengths))
    std_length = float(np.std(episode_lengths))
    success_rate_pct = 100.0 * float(np.mean(episode_successes))

    #Guardamos todo para exportar
    results = {"agent": name,"seed": int(seed),"eval_seed": eval_seed,"model_path": resolved_model_path,"eval_episodes": n_episodes,"mean_reward": mean_reward,"std_reward": std_reward,"mean_length": mean_length,"std_length": std_length,"success_rate_pct": success_rate_pct,"episode_rewards": episode_rewards,"episode_lengths": episode_lengths,"episode_successes": episode_successes,}

    #Printeamos el resumen final
    print(
        f"[RESULT] Retorno: {mean_reward:.2f} ± {std_reward:.2f} | "
        f"Pasos: {mean_length:.2f} ± {std_length:.2f} | "
        f"Éxito: {success_rate_pct:.1f}%",
        flush=True,
    )

    # En modo demostración (--render) no sobrescribimos el JSON de evaluación formal
    #Si no, le damos caña y escribimos el json con lo que se ha probado, para la semilla que toca
    if not render:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{name}_seed{seed}_eval.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[SAVED] {json_path}", flush=True)

    return results


def parse_args() -> argparse.Namespace:
    """Define los argumentos de línea de comandos para evaluación."""
    parser = argparse.ArgumentParser(description="Evaluación voraz (epsilon=0) en MountainCar-v0.")
    parser.add_argument("--config",type=str,default="configs/base.yaml",help="Ruta al archivo YAML de configuración.",)
    parser.add_argument("--agent",type=str,required=True,choices=["random", "qlearning", "double_qlearning"],help="Agente a evaluar.",)
    parser.add_argument("--seed",type=int,default=None,help="Semilla del modelo entrenado (si se omite, usa 'seed' del YAML).",)
    parser.add_argument("--all-seeds",action="store_true",help="Evalúa todas las semillas listadas en 'seeds' del YAML.",)
    parser.add_argument("--model-path",type=str,default=None,help="Ruta manual al archivo .npy (solo para una única semilla).",)
    parser.add_argument("--eval-episodes",type=int,default=None,help="Sobrescribe eval_episodes del YAML (útil junto a --render).",)
    parser.add_argument("--render",action="store_true",help="Muestra el entorno en pantalla (no guarda JSON).",)
    parser.add_argument("--output-dir",type=str,default="results",help="Carpeta donde leer los .npy y guardar los *_eval.json.",)
    return parser.parse_args()


def main() -> None:
    """
    El main es lo que llama a la evaluacion y es igual que el de train. Simplemente comprueba los argumentos del parser, los hiperparametro y tal y llama a la funcion principal
    Si hay varias semillas pues se hace un barrido con todas las semillas
    """
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir)

    if args.all_seeds:
        if args.model_path is not None:
            raise ValueError("No uses --model-path junto con --all-seeds.")#Solo por una semilla porque model path es para analizar de una sola semilla
        seeds = [int(s) for s in config["seeds"]]
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = [int(config["seed"])]

    for seed in seeds:
        evaluate_single_run(agent_name=args.agent,config=config,seed=seed,output_dir=output_dir,model_path=args.model_path,eval_episodes=args.eval_episodes,render=args.render,)

if __name__ == "__main__":
    main()