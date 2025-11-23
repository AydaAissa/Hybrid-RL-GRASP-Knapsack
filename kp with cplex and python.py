 # *********************Importation des bibliohéques*****************
import numpy as np
import csv
import time
import random
# *********************Fonctions pour les approches utilisées*****************



#  la liste des approches utilisées
approche = ["Heuristique constructive", "Recherche locale best improvement", 
            "Heuristique constructive randomisée", "GRASP","tabou"]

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
# Fonction pour la recherche tabou :

def tabou(P, V, b, N, iterations=50, taille_tabou=5):
    
    solution_initiale = heuristique_constructive(P, V, b, N)[0]  
    profit_initial = sum(P[i] for i in range(N) if solution_initiale[i] == 1) 
    
    liste_tabou = []  
    meilleure_solution = solution_initiale.copy()  
    meilleur_profit = profit_initial 

    # Boucle principale de recherche tabou (iterations)
    for _ in range(iterations):
        voisinage = []  
        
        
        for i in range(N):
            if solution_initiale[i] == 1:  
                for j in range(N):
                   
                    if solution_initiale[j] == 0 and V[j] <= V[i] + (b - sum(V[k] for k in range(N) if solution_initiale[k])):
                        voisin = solution_initiale.copy()
                        voisin[i], voisin[j] = 0, 1  
                        
                        
                        if voisin not in liste_tabou:
                            profit_voisin = sum(P[k] for k in range(N) if voisin[k] == 1)  
                            voisinage.append((voisin, profit_voisin))  

       
        if not voisinage:
            break

        voisinage.sort(key=lambda x: x[1], reverse=True)
        
        
        solution_initiale, profit_initial = voisinage[0]

        if profit_initial > meilleur_profit:
            meilleure_solution = solution_initiale.copy()
            meilleur_profit = profit_initial

        
        liste_tabou.append(solution_initiale)
        
        # Si la liste tabou dépasse la taille maximale, supprimer la solution la plus ancienne
        if len(liste_tabou) > taille_tabou:
            liste_tabou.pop(0)

    return meilleure_solution, meilleur_profit





with open("Résultat.csv", "w") as f_write:  # créer et ouvrir le fichier Resultat.csv
    writer = csv.writer(f_write, delimiter=";")  # spécifier le délimiteur des colonnes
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
            # print('P = ', P)
            print()

        # *********************Insérer les approches dans la boucle principale****************

        # Approche 1: Heuristique constructive
        start_time = time.time()
        solution_initiale, profit_initial = heuristique_constructive(P, V, b, N)
        #print("Solution initiale S0 :", solution_initiale)
        print("Profit_initial :", profit_initial)
        end_time = time.time()
        resolution_time = end_time - start_time

        writer.writerow([inst, approche[0],  profit_initial, round(resolution_time, 3)])

        # Approche 2: recherche_locale_best_improvement
        start_time = time.time()
        solution_finale, profit_final = recherche_locale_best_improvement(P, V, b, N, solution_initiale, profit_initial)
        #print("Solution améliorée :", solution_finale)
        print("Profit_final :", profit_final)

        end_time = time.time()
        resolution_time = end_time - start_time

        writer.writerow([inst, approche[1],  int(profit_final), round(resolution_time, 3)])

        # Approche 3: Heuristique constructive randomisée
        start_time = time.time()
        solution_randomisee, profit_randomisee = heuristique_constructive_randomisee(P, V, b, N, param_alpha=0.2)
        end_time = time.time()
        resolution_time = end_time - start_time
        #print("Approche 3 - Solution randomisée :", solution_randomisee)
        print("Profit_randomisee :", profit_randomisee)
        writer.writerow([inst, approche[2], profit_randomisee, round(resolution_time, 3)])

        # Approche 4: GRASP
        start_time = time.time()
        solution_GRASP, profit_GRASP = GRASP(P, V, b, N, iterations=10, alpha=0.2)
        end_time = time.time()
        resolution_time = end_time - start_time
        #print("Approche 4- Solution GRASP :", solution_GRASP)
        print("Profit_GRASP :", profit_GRASP)
        writer.writerow([inst, approche[3], profit_GRASP, round(resolution_time, 3)])

       

        # Approche 5: la recherche tabou
        start_time = time.time()
        solution_tabou, profit_tabou = tabou(P, V, b, N, iterations=50, taille_tabou=5)

        end_time = time.time()
        resolution_time = end_time - start_time
        #print("Approche 5 - Solution Tabou :", solution_tabou)
        print("Profit Tabou :", profit_tabou)
        writer.writerow([inst, approche[4],  profit_tabou, round(resolution_time, 3)])

       
       
      
      
    print("=========================================================")
       
    liste.close()# fermer le fichier liste des instances
f_write.close()


