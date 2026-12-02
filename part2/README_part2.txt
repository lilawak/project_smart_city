===============================================================================
 PARTIE 2 - Externalisation du traitement vers une machine virtuelle Azure
 Projet : Architectures and Infrastructures for AI - Pratique 1 (Smart Lighting)
===============================================================================

Ce fichier contient : le mode d'emploi (README) ET les notes pour le rapport.

-------------------------------------------------------------------------------
 0. CONTENU DU DOSSIER part2/
-------------------------------------------------------------------------------
 server.py               Tache 2.3 - tourne sur la VM : recoit les images,
                         compte les personnes (YOLOv8), ecrit les CSV
 client.py               Tache 2.2 - tourne sur ton PC : capture une image
                         toutes les 5 s (meme code que la partie 1) et l'envoie
 analyze.py              Tache 2.4 - calcule les performances + figure
 requirements_client.txt dependances du PC
 requirements_server.txt dependances de la VM
 README_part2.txt        ce fichier

Schema :  webcam --> client.py (PC) --TCP/JPEG--> server.py (VM Azure, YOLOv8)
                                    <--JSON------ {"people": 3, "proc_ms": 412}

-------------------------------------------------------------------------------
 1. CE QUI A ETE AMELIORE / CHANGE PAR RAPPORT A L'EXEMPLE DU PROF
    (material/send_socket.py et material/receive_socket.py)
-------------------------------------------------------------------------------
 L'idee de base est conservee (client socket -> serveur socket -> YOLOv8 ->
 nombre de personnes renvoye). Les changements :

 1) Le serveur ecoute sur 0.0.0.0 (et non "localhost")
    "localhost" = accessible seulement depuis la machine elle-meme. Sur la VM,
    il faut 0.0.0.0 pour accepter les connexions venant d'Internet.

 2) Port 5000 par defaut (et non 80)   [voir aussi la section 2 "Le port"]
    Sous Linux, un programme normal n'a pas le droit d'utiliser un port < 1024
    (le port 80 demande sudo). 5000 marche sans sudo.

 3) L'image est envoyee en JPEG, pas en "pickle" d'un tableau numpy brut
    a) Taille : une image 1920x1080 brute fait 1920*1080*3 = 6,2 Mo ; en JPEG
       elle fait environ 100-400 Ko (le client enregistre les deux tailles
       dans client_log.csv, colonnes raw_bytes et jpeg_bytes -> tu peux citer
       le rapport exact dans le rapport). Moins de donnees = moins de
       bande passante, reponse plus rapide, moins de cout reseau.
    b) Securite : pickle.loads() sur des donnees recues du reseau peut executer
       du code arbitraire. Avec une VM exposee sur Internet, n'importe qui
       pourrait en profiter. Decoder un JPEG (cv2.imdecode) n'a pas ce risque.

 4) Prefixe de longueur au lieu du mot-marqueur "foto"
    L'exemple cherche le texte "foto" dans chaque paquet de 4096 octets. Si le
    mot est coupe entre deux paquets, ou si ces octets apparaissent dans les
    donnees, l'image est corrompue. Ici : 4 octets = taille N, puis exactement
    N octets lus. Fiable quelle que soit la facon dont TCP decoupe les paquets.

 5) Reponse en JSON, sans pause artificielle
    L'exemple fait sleep(1) puis recv(5) : 1 s de pause qui fausserait la mesure
    du temps de reponse (tache 2.4). Ici le client attend la reponse JSON
    {"ok": true, "people": N, "proc_ms": ...} ; proc_ms = temps de YOLO sur la VM,
    ce qui permet de separer "temps de calcul" et "temps reseau".

 6) Connexion qui reste ouverte, boucle toutes les 5 s, reconnexion auto
    L'exemple envoie UNE image puis s'arrete. Ici le client capture et envoie
    en boucle (comme la partie 1) et se reconnecte tout seul si la connexion
    tombe.

 7) Le serveur accepte plusieurs clients (un thread par client)
    L'exemple accepte un nombre fixe de clients au demarrage (1) puis les
    traite dans une boucle sequentielle. Ici chaque client a son thread, et un
    verrou (Lock) garantit un seul calcul YOLO a la fois (la VM B1s n'a qu'un
    vCPU et 1 Go de RAM). C'est utile pour la partie 3 (plusieurs cameras).

 8) YOLO ne cherche que les personnes, avec le meme seuil que la partie 1
    classes=[0], conf=0.5, modele yolov8n.pt -> le comptage sur la VM est
    directement comparable a celui du PC (partie 1). L'exemple analysait toutes
    les classes puis filtrait a la main.

 9) Journalisation cote serveur (exigee par la tache 2.3 + necessaire a 2.4)
    people_count.csv (timestamp,people), requests.csv (taille recue/envoyee,
    temps de calcul par image) et metrics.csv (CPU et RAM de la VM, 1 mesure
    par seconde).

10) Capture d'image reutilisee de la partie 1
    L'exemple lisait un fichier code en dur (/workspace/Pruebas/image.png) ;
    client.py reprend la lecture de flux/YouTube de capture_count.py (--url).

11) Petites protections : taille d'image max 10 Mo, deconnexion d'un client
    silencieux depuis 120 s, "warm-up" du modele avant d'accepter les clients
    (le 1er calcul YOLO est toujours plus lent).

 Options pour la partie "Advanced" plus tard : --quality (compression JPEG) et
 --max-width (reduction de resolution) dans client.py.

-------------------------------------------------------------------------------
 2. LE PORT (la question 3)
-------------------------------------------------------------------------------
 Une machine a une seule adresse IP, mais plusieurs programmes peuvent y
 recevoir des donnees. Le "port" est un numero (0-65535) qui dit a quel
 programme est destine un paquet : comme le numero d'appartement dans un
 immeuble (l'IP = l'adresse de l'immeuble).

 - Notre serveur Python "ecoute" sur un port, ici 5000.
 - Le client doit connaitre IP de la VM + ce port.
 - Azure BLOQUE par defaut tout ce qui arrive de l'exterieur (sauf SSH, port
   22). Il faut donc creer une regle qui ouvre le port 5000 (voir 3.2),
   sinon le client attend sans reponse (timeout).
 - Le port 80 est reserve (HTTP) et demande sudo ; 5000 evite ce probleme.
   Tu peux en choisir un autre (--port), mais ouvre le meme dans Azure.

-------------------------------------------------------------------------------
 3. TACHE 2.1 - PREPARER LA VM
-------------------------------------------------------------------------------
 Tu as deja cree la VM. A noter pour le rapport : OS, region, taille
 (Standard B1s = 1 vCPU, 1 Go RAM), IP publique, nom d'utilisateur.

 3.1 Connexion
     ssh <utilisateur>@<IP_PUBLIQUE_DE_LA_VM>

 3.2 Ouvrir le port 5000 dans Azure (portail Azure)
     VM -> Mise en reseau (Networking) -> "Ajouter une regle de port d'entree"
       Source                : Adresses IP  -> ton IP publique (recommande,
                               cherche "what is my ip") ; "Any" marche mais
                               expose le serveur a tout Internet
       Plages de ports dest. : 5000
       Protocole             : TCP
       Action                : Autoriser
       Nom                   : allow-tcp-5000
     (Sur les images Ubuntu d'Azure le pare-feu ufw est inactif par defaut ;
      verifie avec : sudo ufw status)
     Si ton IP publique change (autre reseau, redemarrage box), mets la regle a jour.

 3.3 Paquets systeme
     sudo apt-get update
     sudo apt-get install -y python3-pip python3-venv libgl1 libglib2.0-0 ffmpeg

 3.4 Swap (important : 1 Go de RAM ne suffit pas pour installer torch)
     sudo fallocate -l 2G /swapfile
     sudo chmod 600 /swapfile
     sudo mkswap /swapfile
     sudo swapon /swapfile
     free -h            # doit afficher 2 Go de swap
     (La swap disparait au redemarrage ; pour la garder :
      echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab )

 3.5 Environnement Python (evite l'erreur "externally-managed-environment" du
     sujet sans toucher au systeme ; l'alternative du sujet est la commande
     sudo rm -rf /usr/lib/python3.12/EXTERNALLY-MANAGED)
     python3 -m venv ~/venv
     source ~/venv/bin/activate

 3.6 Bibliotheques Python
     # torch version CPU (beaucoup plus leger que la version GPU/CUDA par defaut)
     pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
     pip install --no-cache-dir -r requirements_server.txt
     (--no-cache-dir : evite l'erreur "Killed" par manque de RAM, cf. note 2 du sujet)
     Test : python -c "import cv2, ultralytics, psutil; print('ok')"

     NB : le sujet cite le paquet apt python3-opencv ; ici OpenCV est installe
     par pip (ultralytics le demande), c'est pour cela qu'on installe libgl1.

 3.7 Copier les fichiers sur la VM (depuis ton PC, dans le dossier part2/)
     scp server.py requirements_server.txt <utilisateur>@<IP>:~/
     (yolov8n.pt est telecharge automatiquement par ultralytics au 1er lancement ;
      sinon : scp ../part1/yolov8n.pt <utilisateur>@<IP>:~/ )

-------------------------------------------------------------------------------
 4. TACHES 2.2 et 2.3 - LANCER
-------------------------------------------------------------------------------
 4.1 Sur la VM (venv active)
     python server.py --port 5000 --save-frames
       --save-frames garde les images brutes et annotees (cadres rouges) dans
       results_server/frames/ : utile pour verifier la detection et pour les
       captures du rapport.
     Pour le laisser tourner apres fermeture de SSH :
       nohup python server.py --save-frames > server.log 2>&1 &
       (arret : pkill -f server.py)

 4.2 Sur ton PC (dossier part2/)
     python -m venv .venv ; (activer)  ; pip install -r requirements_client.txt
     Test rapide avec l'image fournie :
       python client.py --host <IP_VM> --url ../material/image.png --max-frames 3
     Test reel (meme flux YouTube/stream que la partie 1) :
       python client.py --host <IP_VM> --url "https://www.youtube.com/watch?v=DjdUEyjx8GM" --interval 5 --duration 15
     Toujours mettre l'URL entre guillemets (PowerShell et le caractere &).

     Sorties :
       PC : results_client/client_log.csv
       VM : results_server/people_count.csv, requests.csv, metrics.csv

     Utilise un dossier --out different (client) / un autre lancement du serveur
     pour chaque essai : les CSV sont completes en mode ajout.

-------------------------------------------------------------------------------
 5. TACHE 2.4 - MESURER LES PERFORMANCES
-------------------------------------------------------------------------------
 5.1 Faire un essai propre de 15 minutes (serveur redemarre, dossiers vides) :
       VM  : python server.py --save-frames --out run_vm1
       PC  : python client.py --host <IP> --url "..." --duration 15 --out run_pc1
 5.2 Recuperer les fichiers de la VM :
       scp -r <utilisateur>@<IP>:~/run_vm1 .
 5.3 Calculer :
       python analyze.py --client run_pc1/client_log.csv \
                         --server run_vm1/requests.csv \
                         --metrics run_vm1/metrics.csv \
                         --price-per-hour <PRIX> --out part2_performance.png
     Le script affiche et la figure contient :
       - temps de reponse (moyenne, mediane, p95, max) et sa decomposition :
         YOLO sur la VM / reseau+encodage
       - bande passante (Ko par image, kbit/s moyen, Go/jour si 24h/24)
         + comparaison avec l'image brute non compressee
       - CPU et RAM de la VM pendant l'essai
       - cout (voir plus bas)
 5.4 Efficacite de detection : ouvre ~10 images de run_vm1/frames/annotated
     (le nom finit par _Np = N personnes detectees), compte a la main les
     personnes visibles, puis cree manual.csv :
         timestamp,people_manual
         2026-12-02 17:53:01,4
     (timestamps copies de client_log.csv). Relance analyze.py avec
     --manual manual.csv : erreur absolue moyenne et % d'images exactes.
     Comme en partie 1, YOLOv8n n'est pas parfait (personnes petites ou
     lointaines) : a mentionner et a comparer avec les resultats locaux.
 5.5 Cout : le prix horaire de la B1s dans ta region est sur la page de tarifs
     Azure (ou dans le portail : Cost Management + Billing -> Cost analysis,
     qui donne aussi le cout reel de la VM, du disque et de la bande passante
     sortante). analyze.py ne calcule que le calcul de la VM ; precise-le.
     Pense a ARRETER (Deallocate) la VM apres les essais : une VM "stoppee"
     depuis l'OS continue d'etre facturee, seule "Deallocated" arrete le calcul.

-------------------------------------------------------------------------------
 6. PROBLEMES COURANTS
-------------------------------------------------------------------------------
 Symptome                                  Cause probable / solution
 ----------------------------------------  ------------------------------------
 Client : timeout / "connection refused"   Regle Azure du port 5000 absente ou
                                           mauvaise IP source ; serveur non
                                           lance ; mauvais --port
 "Killed" pendant pip install              RAM epuisee : creer la swap (3.4),
                                           --no-cache-dir
 "externally-managed-environment"          utiliser le venv (3.5)
 ImportError: libGL.so.1                   sudo apt-get install -y libgl1
 Reponse tres lente la 1re image           normal : chargement du modele ; le
                                           serveur fait un warm-up au demarrage
 Reponses lentes en permanence             B1s = 1 vCPU, credits CPU "burstable"
                                           epuises -> voir CPU dans metrics.csv
 Compte different de la partie 1           meme modele/seuil, mais JPEG (qualite
                                           85) change un peu l'image ; tester
                                           --quality 95
 "bad frame size" cote serveur             un autre programme parle au port 5000

-------------------------------------------------------------------------------
 7. NOTES POUR LE RAPPORT (section Partie 2)
-------------------------------------------------------------------------------
 A. Etapes suivies (a decrire, avec captures d'ecran)
    - Creation de la VM (taille, region, OS, IP) + regle reseau du port 5000
    - Installation (apt, swap, venv, torch CPU, ultralytics) + sortie de
      "free -h" et du test d'import
    - Lancement du serveur (capture de la console) et du client (console avec
      "people: N", temps de reponse)
    - Image annotee recue sur la VM (frames/annotated) a cote de l'image brute
    - Contenu de people_count.csv sur la VM
    - Figure part2_performance.png + sortie texte de analyze.py

 B. Decisions de conception (a justifier)
    - Sockets TCP bruts (comme l'exemple du prof) plutot qu'une API HTTP :
      simple, peu de surcout, bon pour mesurer le cout reseau.
    - JPEG au lieu de pickle d'image brute : taille / bande passante, securite.
    - Prefixe de longueur au lieu d'un marqueur "foto" : fiabilite TCP.
    - Reponse JSON avec le temps de calcul serveur : separer calcul et reseau.
    - Un thread par client + verrou autour de YOLO : prepare la partie 3.
    - yolov8n (nano) : seul modele raisonnable sur 1 vCPU / 1 Go RAM.
    - torch CPU + swap 2 Go : contrainte memoire de la B1s.
    - Regle Azure limitee a l'IP du PC : reduire la surface d'attaque.

 C. Problemes rencontres (liste a completer avec TES vrais problemes ; les
    plus probables sont dans la section 6 : "Killed", externally-managed,
    port ferme, temps de la 1re requete...)

 D. Limites a mentionner honnetement
    - Pas d'authentification ni de chiffrement (TCP en clair) : acceptable
      pour un TP, a ameliorer (TLS / VPN / cle) en production.
    - Mesures de cout = calcul de la VM seulement (+ estimation de donnees).
    - Un seul client et un seul essai de 15 min : variabilite du reseau et
      des credits CPU "burstable" de la B1s.
    - Le temps de reponse inclut le reseau PC <-> region Azure : depend de la
      distance (Maroc -> region choisie).

 E. Conclusions a developper (pistes)
    - Gain : le PC n'a plus besoin de GPU/CPU puissant ; un capteur leger
      peut seulement capturer et envoyer.
    - Prix a payer : latence reseau, bande passante, cout continu de la VM,
      dependance a la connexion.
    - Compare avec la partie 1 (traitement local) : temps de traitement,
      precision identique (meme modele), et annonce la partie 3 (limite du
      nombre de cameras sur une B1s).
===============================================================================
