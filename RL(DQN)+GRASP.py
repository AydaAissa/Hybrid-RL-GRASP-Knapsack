 # *********************Importation des bibliohéques*****************
import numpy as np
import csv
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim

# *********************Fonctions pour les approches utilisées*****************
# Définir le modéle DQN
class DQNAgent(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQNAgent, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, x):
        return self.network(x)
# Fonction pour entrainer l'agent DQN
def train_dqn(agent, memory, optimizer, batch_size, gamma):
    if len(memory) < batch_size:
        return
    
    batch = random.sample(memory, batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(states, dtype=torch.float32)
    actions = torch.tensor(actions, dtype=torch.long)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    next_states = torch.tensor(next_states, dtype=torch.float32)
    dones = torch.tensor(dones, dtype=torch.float32)

    q_values = agent(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    next_q_values = agent(next_states).max(1)[0]
    target_q_values = rewards + (gamma * next_q_values * (1 - dones))

    loss = nn.MSELoss()(q_values, target_q_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
# Intégration de DQN avec GRASP
def DQN_optimization(P, V, b, N, initial_solution, episodes=100, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.1):
    input_dim = N
    output_dim = N  # Nombre d'actions possibles (un par objet)
    
    agent = DQNAgent(input_dim, output_dim)
    optimizer = optim.Adam(agent.parameters(), lr=0.001)
    memory = []
    batch_size = 32

    state = np.array(initial_solution, dtype=np.float32)
    best_solution = state.copy()
    best_profit = sum(P[i] for i in range(N) if best_solution[i] == 1)

    for episode in range(episodes):
        current_state = state
        done = False

        while not done:
            if random.random() < epsilon:
                action = random.randint(0, N - 1)  # Exploration
            else:
                with torch.no_grad():
                    action = torch.argmax(agent(torch.tensor(current_state, dtype=torch.float32))).item()  # Exploitation

            # Transition vers un nouvel état
            next_state = current_state.copy()
            next_state[action] = 1 - next_state[action]  # Toggle inclusion/exclusion
            
            # Calculer la récompense
            profit = sum(P[i] for i in range(N) if next_state[i] == 1)
            if sum(V[i] for i in range(N) if next_state[i] == 1) <= b:  # Vérifier la validité
                reward = profit
            else:
                reward = -1  # Pénalisation

            # Mettre à jour la mémoire
            memory.append((current_state, action, reward, next_state, done))
            current_state = next_state

            # Mise à jour de la meilleure solution
            if profit > best_profit and sum(V[i] for i in range(N) if next_state[i] == 1) <= b:
                best_solution = next_state.copy()
                best_profit = profit

            # Fin de l'épisode si état terminal ou solution invalide
            if done or sum(V[i] for i in range(N) if next_state[i] == 1) > b:
                done = True

        # Entraîner l'agent
        train_dqn(agent, memory, optimizer, batch_size, gamma)

        # Décroissance de epsilon
        epsilon = max(epsilon * epsilon_decay, epsilon_min)

    return best_solution, best_profit



#  la liste des approches utilisées
approche = ["Heuristique constructive randomisée", "GRASP"]
# Fonction pour l'heuristique constructive : création de S0
def heuristique_constructive(P, V, b, N):
    
    ratio = [(P[i] / V[i], i) for i in range(N)]
    ratio.sort(reverse=True)  

    solution = [0] * N 
    capacite_restante = b
    profit_total = 0

    for r, i in ratio:  
        if V[i] <= capacite_restante:  
            solution[i] = 1
            capacite_restante -= V[i]
            profit_total += P[i]

    return solution, profit_total

# Fonction pour la recherche locale : amélioration de S0
def recherche_locale_best_improvement(P, V, b, N, solution_initiale, profit_initial):
    solution = solution_initiale.copy()
    meilleur_profit = profit_initial

    amelioration = True
    while amelioration:
        amelioration = False
        meilleur_delta = 0
        meilleur_i, meilleur_j = -1, -1

        for i in range(N):  
            if solution[i] == 1:
                for j in range(N):  
                    if solution[j] == 0 and V[j] <= V[i] + (b - sum(V[k] for k in range(N) if solution[k])):
                       
                        delta = P[j] - P[i]
                        if delta > meilleur_delta:  
                            meilleur_delta = delta
                            meilleur_i, meilleur_j = i, j

       
        if meilleur_delta > 0:
            solution[meilleur_i], solution[meilleur_j] = 0, 1
            meilleur_profit += meilleur_delta
            amelioration = True

    return solution, meilleur_profit

# Fonction pour l'heuristique constructive randomisee :

def heuristique_constructive_randomisee(liste_profits, liste_volumes, capacite_maximale, nombre_objets, param_alpha=0.2):
    
    ratios_profits_volumes = [(liste_profits[i] / liste_volumes[i], i) for i in range(nombre_objets)]
    ratios_profits_volumes.sort(reverse=True)

    solution_binaire = [0] * nombre_objets
    capacite_residuelle = capacite_maximale
    profit_courant = 0

    while capacite_residuelle > 0:
        
        taille_LRC = int(len(ratios_profits_volumes) * param_alpha) + 1
        liste_restreinte = ratios_profits_volumes[:taille_LRC]

        if not liste_restreinte:
            break
        _, index_objet = random.choice(liste_restreinte)
        if liste_volumes[index_objet] <= capacite_residuelle:
            solution_binaire[index_objet] = 1
            capacite_residuelle -= liste_volumes[index_objet]
            profit_courant += liste_profits[index_objet]

        ratios_profits_volumes.remove((liste_profits[index_objet] / liste_volumes[index_objet], index_objet))

    return solution_binaire, profit_courant
    # Fonction pour la GRASP :
def GRASP(P, V, b, N, iterations=10, alpha=0.2):
    meilleure_solution = None
    meilleur_profit = 0

    for _ in range(iterations):
        
        solution_initiale, profit_initial = heuristique_constructive_randomisee(P, V, b, N, alpha)

        
        solution_finale, profit_final = recherche_locale_best_improvement(P, V, b, N, solution_initiale, profit_initial)

        
        if profit_final > meilleur_profit:
            meilleure_solution = solution_finale
            meilleur_profit = profit_final

    return meilleure_solution, meilleur_profit






with open("RésultatRL1.csv", "w") as fRL_write:  # créer et ouvrir le fichier Resultat.csv
    writer = csv.writer(fRL_write, delimiter=";")  # spécifier le délimiteur des colonnes
    writer.writerow(["instance", "approche", "PFinal", "temps(s)"])  # écrire les noms des colonnes dans Resultat.csv
    liste = open("all.txt", "r")  # ouvrir la liste des instances
    nb_inst = liste.readline()  # lire le nombre des instances à résoudre
    print("nb_inst=", int(nb_inst))  # affichage du nombre des instances à résoudre pour vérification

    for j in range(int(nb_inst)):  # boucle pour lire et résoudre les instances une par une
        inst = liste.readline()  # lire le nom de l'instance j à résoudre
        
        # Si ce n'est pas la dernière ligne, on enlève le \n à la fin de la ligne
        if j < int(nb_inst) - 1:
            inst = inst[:-1]  # enlever le \n
        print('Nom instance : ', inst)

        with open(inst.strip()) as f:  # ouvrir l'instance lue
            N = int(f.readline())  # lire le nombre d'objets et le sauvegarder dans la variable N
            print("N = ", N)
            b = int(f.readline())  # lire la capacité du sac et la sauvegarder dans la variable b
            V = {}  # déclaration d'un tableau pour les volumes des objets
            P = {}  # déclaration d'un tableau pour les profits des objets
            for i in range(N):
                P[i], V[i] = [int(x) for x in next(f).split()]  # remplir les tableaux P et V
            #print('V = ', V)
            #print('P = ', P)
            print()

        # *********************Insérer les approches dans la boucle principale****************

        

        # Approche 4: GRASP
        start_time = time.time()
        solution_GRASP, profit_GRASP = GRASP(P, V, b, N, iterations=10, alpha=0.2)
        end_time = time.time()
        resolution_time = end_time - start_time
        #print("Approche 4- Solution GRASP :", solution_GRASP)
        print("Profit_GRASP :", profit_GRASP)
        writer.writerow([inst, approche[1], profit_GRASP, round(resolution_time, 3)])

        # Approche 5: GRASP + DQN
        start_time = time.time()
        solution_GRASP, profit_GRASP = GRASP(P, V, b, N, iterations=10, alpha=0.2)
        solution_DQN, profit_DQN = DQN_optimization(P, V, b, N, solution_GRASP, episodes=100)
        end_time = time.time()

        #print("Approche 5 - Solution DQN :", solution_DQN)
        print("Profit_DQN :", profit_DQN)
        writer.writerow([inst, "GRASP + DQN", profit_DQN, round(end_time - start_time, 3)])

       

       

       
       
      
      
    print("=========================================================")
       
    liste.close()# fermer le fichier liste des instances
fRL_write.close()


