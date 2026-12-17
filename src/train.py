import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

#Importa los agentes ya programados asi como el control de epsilon y el discretizador de estados.
from src.agents import DoubleQLearning, QLearning, RandomAgent
from src.discretizer import StateDiscretizer
from src.epsilon_greedy import create_epsilon_greedy


def load_config(config_path: str | Path) -> dict:
    """
    La funcion abre el fichero en modo de LECTURA, y guarda directamente los parametros (bueno hiperparametros) que habiamos puesto en el fichero en un diccionario.
    Luego del diccionario pues elegimos o asignamos el hiperparametro que nos interese y festa.

    :param config_path: El archivo .yaml que vamos a abrir, en el sitio donde se encuentra
    :return: El diccionario guardado con los parametros del .yaml
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_agent(agent_name: str,config: dict,n_actions: int,rng: np.random.Generator,):
    """
    Es la funcion más importante, la que crea los agentes que aprenden y ayudan a coger la mejor accion (o el random, que es random solo)

    :param agent_name: El nombre del agente que se quiere crear, es decir, el tipo de agente
    :param config: El diccionario con los hiperparametros (realmente será el que conseguimos del load_config())
    :param n_actions: El numero de acciones posibles por nuestros agentes
    :param rng: La semilla aleatoria para generar valores (sirve para random, explorar, DoubleQ-learning y epsilon-greedy)
    :return: Devuelve el Agente creado, segun el tipo
    """
    name = agent_name.lower()#Comprueba el nombre del agente
    if name == "random":
        # Si es tipo random, lo instancia y lo devuelve sin mas
        return RandomAgent(n_actions=n_actions, rng=rng)

    #Ahora, el agente random solo necesita numero de acciones y la semilla, ahora leemos el resto de hiperparametros para los otros agentes
    bins = tuple(int(b) for b in config["bins"])# El numero de estados, en discreto, por variable
    alpha = float(config["alpha"]) #Tasa de aprendizaje
    gamma = float(config["gamma"]) #Tasa de mantenimiento

    #Facil ahora comprueba el nombre e instancia el que le toque
    if name == "qlearning":
        return QLearning(bins=bins, n_actions=n_actions, alpha=alpha, gamma=gamma, rng=rng)
    if name == "double_qlearning":
        return DoubleQLearning(bins=bins, n_actions=n_actions, alpha=alpha, gamma=gamma, rng=rng)

    #Si el nombre no se reconoce, porque es incorrecto o no esta entre los que tenemos programados pues devuelve un error
    raise ValueError(
        f"Agente desconocido: '{agent_name}'. Usa 'random', 'qlearning' o 'double_qlearning'."
    )


def train_single_run(agent_name: str,config: dict,seed: int,output_dir: Path,) -> dict:
    """
    Es el bucle principal, donde se hacer EL ENTRENAMIENTO. Aqui se eligen las acciones se entrena a la tabla Q y todo eso, lo que despues sirve para validar
    El propio valor de epsilon greedy es el que controla la parte de entrenamiento y validacion con la probabilidad de explorar

    :param agent_name: El nombre del agente con el que se va a entrenar
    :param config: Los hiperparametros, que saldran del .yalm
    :param seed: La semilla elegida, se pone asi por si se eligen varias del yalm
    :param output_dir: El directorio de salida donde se guarda el entreno
    :return:
    """

    #Crea la carpeta Results por si no se ha creado, para guardar las cosas
    output_dir.mkdir(parents=True, exist_ok=True)
    """
    Vale lo que hacemos aqui es CREAR EL ENTORNO, utilizando el hiperparametro de su nombre, que esta dentro de config, el diccionario del .yaml, que llega aqui como parametro y que se lee del fichero en la anterior función 
    Luego la semilla que tenemos la añadimos al entorno, para asegurarnos los mismos resultados
    """
    rng = np.random.default_rng(seed)
    env = gym.make(config["env_id"])
    env.action_space.seed(seed)

    """
    Okey lo siguiente es sacar el estado discretizado. Para eso extraemos primero el numero de bins o de estados en los que queremos dividir el continuo
    Miramos el maximo y el minimo valor de los estados del entorno y dividimos en bins estados discretos.
    """
    bins = tuple(int(b) for b in config["bins"])
    discretizer = StateDiscretizer(
        low=env.observation_space.low,
        high=env.observation_space.high,
        bins=bins,
    )
    n_actions = int(env.action_space.n)#Numero de acciones del entorno

    """
    Aquí tenemos dos lineas SUMAMENTE IMPORTANTES. Lo primero, llamamos al generador del agente, segun el nombre que le hayamos dicho (es la funcion de arriba) que devuelve EL AGENTE YA CREADO, de la clase que toque
    Luego esa clase es ya con la que ya vamos a trabajar, la que realiza la accion, actualiza la Q-table, y en pocas palabras APRENDE Y SE ENTRENA
    También creamos el objeto epsilon_greedy que nos ayudara a saber cuando explotar y cuando explorar. Todas usan los hiperparametros del .yaml 
    """
    agent = create_agent(agent_name, config, n_actions, rng)
    epsilon_greedy = create_epsilon_greedy(config, rng)#Ojo no llamamos al iniciador, si no a la clase que definimos en el mismo archivo para instanciar

    #Lee el número de episodios total del entrenamiento, asi como el numero donde dijimos que imprimiriamos el progreso medio
    total_episodes = int(config["total_episodes"])
    log_interval = int(config["log_interval"])

    # Aqui almacenaremos en futuro el recorrido completo del episodio
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    episode_successes: list[int] = []
    epsilons: list[float] = []

    #Antes del bucle principal, hacemos un print que basicamente nos dice:
    print(
        f"\n[TRAIN] Agente: {agent_name} | Semilla: {seed} | "#El agente que usamos para entrenar, y la semilla del entorno
        f"Episodios: {total_episodes} | Bins: {bins} | "#El numero de episodios de entrenamiento que se va a llevar a cabo
        f"alpha={config['alpha']}, gamma={config['gamma']}",#Las tasas de aprendizaje y de retención que son hiperparametros definidos
        flush=True,
    )

    start_time = time.perf_counter()#Empezamos para medir cuanto tarda nuestro algoritmo

    """
    Vale ahora viene el bucle principal. Basicamente este bucle es el QUE REALIZA los episodios de simulacion, el entreno
    El agente va generando acciones segun epsilon, que se va reescribiendo y ejecutando las acciones. Tambien es donde aprende realmente, donde estima los valores Q
    """
    for episode in range(total_episodes):#Recorre todos los episodios
        if episode == 0:
            state, _ = env.reset(seed=seed)#Si es el primer episodio, ajusta la semilla
        else:
            state, _ = env.reset()#Si no, simplemente resetea el entorno para que vuelva al estado inicial

        #env.reset() devuelve el estado inicial, pero nuestras tablas son tablas, y el estado inicial es continuo por tanto lo primero es DISCRETIZAR
        state_d = discretizer.discretize_state(state)

        #Definimos antes de dar ningun paso la variable que mide el numero de pasos y también la recompensa (lo que queremos maximizar al final)
        total_reward = 0.0
        steps = 0

        while True:
            """
            Vale aqui es la primera parte. Epsilon Greedy decide si EXPLOTAR O EXPLORAR
            Para ello, le pedimos a la funcion de epsilon greedy random action, que recordemos, devuelve TRUE si se explora con probabilidad epsilon
            Si exploramos, elegimos una accion al azar entre las 3 posibles
            Si explotamos, le delegamos al agente la seleccion de la accion, si es Q-learning mirara su tabla Q y devolvera el maximo en el estado state_d
            """
            if epsilon_greedy.random_action():
                action = int(rng.integers(0, n_actions))
            else:
                action = agent.select_action(state_d, epsilon=0.0)

            #Ahora aplicamos la accion que nos ha elegido el agente, sea aleatoria o con sentido al entorno, y leemos a que estado nos ha llevado, recompensa, si ha terminado o si se ha truncado (200 episodios max en mountain car)
            next_state, reward, terminated, truncated, _ = env.step(action)

            #Luego discretizamos el nuevo estado
            next_state_d = discretizer.discretize_state(next_state)

            #Y llamamos al agente para que actualice la tabla Q. Segun el agente pues lo hara de una forma u otra.
            #No hay sarsa osea que no necesita la proxima acción, solo el estado
            agent.update_q_table(state_d, action, next_state_d, float(reward), bool(terminated))

            #Sumamos recompensa total, un paso y cambiamos el estado
            total_reward += float(reward)
            steps += 1
            state_d = next_state_d

            #Si es terminal o ya se han llegado al final cortamos, si no, otro paso
            if terminated or truncated:
                break

        # Guardamos métricas del episodio antes de reducir epsilon
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        episode_successes.append(int(terminated))
        epsilons.append(float(epsilon_greedy.epsilon))

        # Decaimiento de epsilon UNA vez por episodio. Como ya ha acabado un episodio pues le aplicamos el paso al epsilon, segun el tipo que hayamos creado
        epsilon_greedy.step()

        #Printeamos ahi un resumen de lo que llevamos, si el episodio cuadra con el valor cada cuanto ibamos a revisar
        if (episode + 1) % log_interval == 0 or episode == 0:
            window = min(log_interval, len(episode_rewards))
            mean_r = float(np.mean(episode_rewards[-window:]))
            success_rate = 100.0 * float(np.mean(episode_successes[-window:]))
            print(
                f"  Ep {episode + 1:5d}/{total_episodes} | "
                f"Retorno medio ({window}): {mean_r:7.2f} | "
                f"Éxito: {success_rate:5.1f}% | "
                f"epsilon: {epsilons[-1]:.4f}",
                flush=True,
            )

    #Cuando acabamos, cerramos el entorno y paramos el tiempo
    training_time_sec = float(time.perf_counter() - start_time)
    env.close()

    #Por ultimo guardamos la tabla Q que ha entrenado el agente, que luego podra ser leida
    model_path_str: str | None = None
    if agent_name.lower() != "random": #Si es agente random no la guardamos
        model_path = output_dir / f"{agent_name.lower()}_seed{seed}.npy"#Se guarda en el directorio que le dijimos, se lee como la tabla Q generada por el agente agente con semilla tal
        agent.save_q_table(str(model_path))
        model_path_str = str(model_path)

    # Guardamos en un JSON los resultados del entrenamiento, con sus especificaciones. Los hiperparametros, el modelo, el tiempo el numero de pasos etc
    results = {
        "agent": agent_name.lower(),#Agente que se uso
        "seed": int(seed),#Semilla
        "config": config,#Hiperparametros .yaml
        "model_path": model_path_str,#El path de la tabla Q (en double Q-learning guarda la media)
        "training_time_sec": training_time_sec, #Tiempo de entrenamiento
        "total_steps": int(sum(episode_lengths)), #Número de pasos
        "episode_rewards": episode_rewards, #Recompensas
        "episode_lengths": episode_lengths, #Longitud de los episodios
        "episode_successes": episode_successes, #Cuando se ha terminado y eso
        "epsilons": epsilons, #Epsilon, su avance que hemos guardado antes
    }

    #Hacemos el json
    json_path = output_dir / f"{agent_name.lower()}_seed{seed}_train.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    #Resumen final
    print(
        f"[DONE] Tiempo: {training_time_sec:.2f} s | "
        f"Pasos totales: {results['total_steps']} | "
        f"Resultados: {json_path}",
        flush=True,
    )
    return results


def parse_args() -> argparse.Namespace:
    """
    Define los argumentos de línea de comandos para reproducibilidad desde README.
    Simplemente permite meterle algoritmos desde fuera para poder hacer funcionar esto
    """
    parser = argparse.ArgumentParser(description="Entrenamiento de agentes RL en MountainCar-v0.")
    parser.add_argument("--config",type=str,default="configs/base.yaml",help="Ruta al archivo de configuración YAML.",)
    parser.add_argument("--agent",type=str,required=True,choices=["random", "qlearning", "double_qlearning"],help="Agente a entrenar.",)
    parser.add_argument("--seed",type=int,default=None,help="Semilla única a ejecutar (si se omite, usa 'seed' del YAML).",)
    parser.add_argument("--all-seeds",action="store_true",help="Ejecuta todas las semillas listadas en 'seeds' del YAML.",)
    parser.add_argument("--output-dir",type=str,default="results",help="Carpeta donde guardar los .json y .npy.",)
    return parser.parse_args()


def main() -> None:
    args = parse_args()#Lee los parametros del parser y comienza el entrenamiento.
    config = load_config(args.config)#Lee los hiperparametros del .yalm.
    output_dir = Path(args.output_dir)#Guarda el directorio de salida

    if args.all_seeds:
        #Guarda las semillas del barrido
        seeds = [int(s) for s in config["seeds"]]
    elif args.seed is not None:
        #Permito con esto introducir una semilla nueva
        seeds = [int(args.seed)]
    else:
        #Usa la semilla que viene en el yalm, en los hiperparametros
        seeds = [int(config["seed"])]

    for seed in seeds:
        #Entrena una vez por semilla, si hay varias un entreno por semilla, que se guarda en el json y las tablas Q
        train_single_run(agent_name=args.agent, config=config, seed=seed, output_dir=output_dir)



if __name__ == "__main__":
    main()