"""
analizza_occhi_yang.py
Replica, su un dataset di prova, il rilevamento dei volti generati da StyleGAN basato sulla
posizione degli occhi: la GANEyeDistance di Yang, Singh e Menczer (2024), paragrafo 4.3 della tesi.

Il calcolo segue l'implementazione pubblicata dagli autori
(github.com/osome-iu/fake_gan_accounts, file ganed/__init__.py), scritta qui direttamente con dlib:
  - immagine aperta in RGB; volto cercato con il rilevatore HOG di dlib (un ingrandimento);
  - landmark con il modello a 5 punti di dlib; il centro di ogni occhio è il punto medio dei suoi
    due angoli (punti 2-3: occhio a sinistra nell'immagine; punti 0-1: occhio a destra);
  - coordinate divise per larghezza e altezza dell'immagine;
  - posizione attesa degli occhi fissata dagli autori;
  - GANEyeDistance = (distanza occhio sinistro + distanza occhio destro) / (2 * radice di 2),
    pari a 1 se nell'immagine non c'è un volto o ce n'è più di uno;
  - immagine segnalata come sospetta se la GANEyeDistance è minore di 0,02.

Passaggi dello script:
  1. controlla che le immagini siano identiche a quelle registrate (registri degli hash);
  2. se manca, crea il gruppo 4 (volti del gruppo 1 ingranditi del 5, 10, 15 o 20%);
  3. scarica, se manca, il modello di dlib a 5 punti;
  4. calcola la GANEyeDistance per ogni immagine e conta le immagini segnalate per gruppo;
  5. salva tabelle, parametri e grafici nella cartella "risultati_yang".

Uso:  avvia_yang.bat   (oppure:  python analizza_occhi_yang.py)
"""

import bz2
import csv
import datetime
import hashlib
import os
import platform
import sys
import urllib.request


def pausa():
    if "--senza-pausa" not in sys.argv:
        input("\nPremi Invio per chiudere questa finestra...")


try:
    import cv2
    import dlib
    import numpy as np
    from PIL import Image, ImageFile
except ModuleNotFoundError as errore:
    print(f"ERRORE: manca una libreria ({errore.name}).")
    print("Installa le librerie con:  pip install dlib-bin opencv-python numpy pillow matplotlib")
    pausa()
    sys.exit(1)

ImageFile.LOAD_TRUNCATED_IMAGES = True  # come nella libreria face_recognition usata da Yang et al.

# ------------------------------------------------------------------ parametri di Yang et al. (2024)
OCCHIO_SX_ATTESO = (0.3808205078125, 0.4770548828125)
OCCHIO_DX_ATTESO = (0.6152169921875, 0.4771314453125)
SOGLIA = 0.02
# ------------------------------------------------------------------ parametri dell'esperimento
SOGLIE_SENSIBILITA = [0.01, 0.015, 0.02, 0.025, 0.03]
ZOOM_GRUPPO4 = [1.05, 1.10, 1.15, 1.20]

CARTELLA = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(CARTELLA, "dataset")
RISULTATI = os.path.join(CARTELLA, "risultati_yang")
MODELLO = os.path.join(CARTELLA, "modelli", "shape_predictor_5_face_landmarks.dat")
URL_MODELLO = "http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2"
GRUPPI = {
    "gruppo1_stylegan": os.path.join(DATASET, "gruppo1_stylegan"),
    "gruppo2_reali_lfw": os.path.join(DATASET, "gruppo2_reali_lfw"),
    "gruppo3_reali_ffhq": os.path.join(DATASET, "gruppo3_reali_ffhq"),
    "gruppo4_stylegan_ritagliati": os.path.join(DATASET, "gruppo4_stylegan_ritagliati"),
}
REGISTRO = os.path.join(DATASET, "registro_hash.csv")
REGISTRO_G4 = os.path.join(DATASET, "registro_hash_gruppo4.csv")
ESTENSIONI = (".jpg", ".jpeg", ".png")


def elenca(cartella):
    if not os.path.isdir(cartella):
        return []
    return sorted(f for f in os.listdir(cartella) if f.lower().endswith(ESTENSIONI))


def sha256(percorso):
    with open(percorso, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ 1. integrità del dataset
def verifica_registro(registro):
    """Confronta ogni file elencato nel registro con il suo hash. Restituisce il numero di differenze."""
    diversi = 0
    with open(registro, encoding="utf-8") as f:
        for riga in csv.DictReader(f):
            p = os.path.join(DATASET, riga["gruppo"], riga["file"])
            if not os.path.exists(p) or sha256(p) != riga["sha256"]:
                diversi += 1
                print(f"  hash diverso o file mancante: {riga['gruppo']}/{riga['file']}")
    return diversi


# ------------------------------------------------------------------ 2. gruppo 4
def crea_gruppo4():
    """Ritaglia il centro di ogni volto del gruppo 1 e lo riporta alla dimensione originale
    (ingrandimento leggero, come descritto da Ricker et al., 2024, p. 18)."""
    origine, destinazione = GRUPPI["gruppo1_stylegan"], GRUPPI["gruppo4_stylegan_ritagliati"]
    os.makedirs(destinazione, exist_ok=True)
    righe = []
    for k, nome in enumerate(elenca(origine)):
        img = cv2.imdecode(np.fromfile(os.path.join(origine, nome), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        zoom = ZOOM_GRUPPO4[k % len(ZOOM_GRUPPO4)]
        ch, cw = int(round(h / zoom)), int(round(w / zoom))
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        ritaglio = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC)
        nuovo = f"ritagliato_{zoom:.2f}_{os.path.splitext(nome)[0]}.png"
        ok, buf = cv2.imencode(".png", ritaglio)
        if not ok:
            raise IOError(f"impossibile salvare {nuovo}")
        buf.tofile(os.path.join(destinazione, nuovo))
        righe.append(["gruppo4_stylegan_ritagliati", nuovo, sha256(os.path.join(destinazione, nuovo)), nome, zoom])
    with open(REGISTRO_G4, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gruppo", "file", "sha256", "file_di_origine", "ingrandimento"])
        w.writerows(righe)
    print(f"  gruppo 4 creato: {len(righe)} immagini, hash registrati in {os.path.basename(REGISTRO_G4)}")


# ------------------------------------------------------------------ 3. modello
def scarica_modello():
    if os.path.exists(MODELLO):
        return
    os.makedirs(os.path.dirname(MODELLO), exist_ok=True)
    print(f"  scarico il modello a 5 punti da {URL_MODELLO}")
    with urllib.request.urlopen(URL_MODELLO, timeout=120) as risposta:
        dati = bz2.decompress(risposta.read())
    with open(MODELLO, "wb") as f:
        f.write(dati)


# ------------------------------------------------------------------ 4. GANEyeDistance
def leggi_rgb(percorso):
    """Come face_recognition.load_image_file: apertura con PIL e conversione in RGB."""
    with Image.open(percorso) as im:
        return np.array(im.convert("RGB"))


def gan_eye_distance(img, rilevatore, predittore):
    """Restituisce (GANEyeDistance, numero di volti, xS, yS, xD, yD).
    Le coordinate sono None se nell'immagine non c'è esattamente un volto."""
    volti = rilevatore(img, 1)
    if len(volti) != 1:
        return 1.0, len(volti), None, None, None, None
    p = predittore(img, volti[0]).parts()
    h, w = img.shape[:2]
    xs, ys = (p[2].x + p[3].x) / 2 / w, (p[2].y + p[3].y) / 2 / h  # occhio a sinistra nell'immagine
    xd, yd = (p[0].x + p[1].x) / 2 / w, (p[0].y + p[1].y) / 2 / h  # occhio a destra nell'immagine
    d = (np.hypot(xs - OCCHIO_SX_ATTESO[0], ys - OCCHIO_SX_ATTESO[1])
         + np.hypot(xd - OCCHIO_DX_ATTESO[0], yd - OCCHIO_DX_ATTESO[1])) / (2 * np.sqrt(2))
    return float(d), 1, xs, ys, xd, yd


def main():
    for nome in ("gruppo1_stylegan", "gruppo2_reali_lfw", "gruppo3_reali_ffhq"):
        if not elenca(GRUPPI[nome]):
            sys.exit(f"Cartella vuota o mancante: {GRUPPI[nome]}")
    os.makedirs(RISULTATI, exist_ok=True)

    print("[1/5] Controllo degli hash dei gruppi 1-3")
    if os.path.exists(REGISTRO):
        diversi = verifica_registro(REGISTRO)
        print("  tutti gli hash corrispondono." if diversi == 0 else f"  {diversi} file non corrispondono!")
    else:
        print("  ATTENZIONE: registro_hash.csv non trovato, controllo saltato.")

    print("[2/5] Gruppo 4 (volti StyleGAN ingranditi)")
    if elenca(GRUPPI["gruppo4_stylegan_ritagliati"]) and os.path.exists(REGISTRO_G4):
        diversi = verifica_registro(REGISTRO_G4)
        print("  gruppo 4 già presente: tutti gli hash corrispondono." if diversi == 0
              else f"  gruppo 4 già presente: {diversi} file non corrispondono!")
    else:
        crea_gruppo4()

    print("[3/5] Modello di dlib a 5 punti")
    scarica_modello()
    try:
        predittore = dlib.shape_predictor(MODELLO)
    except RuntimeError:
        sys.exit(f"Il file {MODELLO} è danneggiato: cancellalo e rilancia lo script.")
    rilevatore = dlib.get_frontal_face_detector()
    print(f"  sha256 del modello: {sha256(MODELLO)}")

    print("[4/5] Calcolo della GANEyeDistance (può richiedere alcuni minuti)")
    righe, riepilogo = [], []
    for gruppo, cartella in GRUPPI.items():
        n_tot = n_un_volto = n_segn = 0
        for nome in elenca(cartella):
            d, n_volti, xs, ys, xd, yd = gan_eye_distance(leggi_rgb(os.path.join(cartella, nome)),
                                                          rilevatore, predittore)
            segnalata = int(d < SOGLIA)
            n_tot += 1
            n_un_volto += n_volti == 1
            n_segn += segnalata
            coord = [round(v, 5) for v in (xs, ys, xd, yd)] if xs is not None else ["", "", "", ""]
            righe.append([gruppo, nome, n_volti, round(d, 6), *coord, segnalata])
        riepilogo.append([gruppo, n_tot, n_un_volto, n_segn, round(100 * n_segn / n_tot, 1)])
        print(f"  {gruppo}: un solo volto in {n_un_volto} immagini su {n_tot}")

    print("[5/5] Risultati")
    salva_tabelle(righe, riepilogo)
    grafici(righe)
    print(f"\nRisultati salvati nella cartella: {RISULTATI}")


# ------------------------------------------------------------------ 5. risultati
def salva_tabelle(righe, riepilogo):
    with open(os.path.join(RISULTATI, "risultati_per_immagine.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gruppo", "file", "volti_trovati", "gan_eye_distance",
                    "x_occhio_sx", "y_occhio_sx", "x_occhio_dx", "y_occhio_dx", "segnalata"])
        w.writerows(righe)
    with open(os.path.join(RISULTATI, "riepilogo.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gruppo", "immagini_valutate", "un_solo_volto", "segnalate_come_sospette",
                    "percentuale_segnalate"])
        w.writerows(riepilogo)

    tabella = []
    for s in SOGLIE_SENSIBILITA:
        riga = [s]
        for g in GRUPPI:
            valori = [r[3] for r in righe if r[0] == g]
            riga.append(f"{sum(v < s for v in valori)}/{len(valori)}")
        tabella.append(riga)
    with open(os.path.join(RISULTATI, "tabella_sensibilita.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["soglia", *GRUPPI])
        w.writerows(tabella)

    with open(os.path.join(RISULTATI, "parametri.txt"), "w", encoding="utf-8") as f:
        f.write(f"data esecuzione: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"python {platform.python_version()}, dlib {dlib.__version__}, opencv {cv2.__version__}, "
                f"numpy {np.__version__}\n")
        f.write("metodo: GANEyeDistance di Yang, Singh e Menczer (2024), "
                "come in github.com/osome-iu/fake_gan_accounts (ganed/__init__.py)\n")
        f.write(f"modello: {os.path.basename(MODELLO)}, sha256 {sha256(MODELLO)}\n")
        f.write(f"posizione attesa: occhio sinistro {OCCHIO_SX_ATTESO}, occhio destro {OCCHIO_DX_ATTESO}\n")
        f.write(f"soglia: GANEyeDistance < {SOGLIA}\n")
        f.write(f"ingrandimenti gruppo 4: {ZOOM_GRUPPO4}\n")

    print("\n  gruppo                         valutate  1 volto  segnalate      %")
    for g, t, v, s, p in riepilogo:
        print(f"  {g:30s} {t:8d} {v:8d} {s:10d} {p:6.1f}")
    print("\n  Lettura: nel gruppo 1 le segnalate sono volti generati riconosciuti; nei gruppi 2 e 3")
    print("  sono falsi allarmi; nel gruppo 4 le NON segnalate sono volti generati sfuggiti al controllo.")
    print("  Come in Yang et al., un'immagine senza volto o con più volti vale 1 e non è segnalata.")
    print("\n  Sensibilità alla soglia (segnalate / immagini valutate):")
    print("  soglia   " + "  ".join(g.split("_")[0] for g in GRUPPI))
    for riga in tabella:
        print(f"  {riga[0]:<6}  " + "  ".join(f"{x:>8}" for x in riga[1:]))


def grafici(righe):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib non installato: grafici saltati.")
        return
    # istogramma della GANEyeDistance per gruppo (solo immagini con un volto), con la soglia
    plt.figure(figsize=(8, 4.5))
    for g in GRUPPI:
        d = [r[3] for r in righe if r[0] == g and r[2] == 1]
        if d:
            plt.hist(d, bins=50, range=(0, 0.1), alpha=0.5, label=g)
    plt.axvline(SOGLIA, color="black", linestyle="--", label=f"soglia = {SOGLIA}")
    plt.xlabel("GANEyeDistance (valori oltre 0,1 non mostrati)")
    plt.ylabel("numero di immagini")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RISULTATI, "istogramma_gan_eye_distance.png"), dpi=200)
    plt.close()
    # sovrapposizione: media dei pixel di 50 immagini per gruppo
    fig, assi = plt.subplots(1, len(GRUPPI), figsize=(3 * len(GRUPPI), 3.3))
    for asse, (gruppo, cartella) in zip(assi, GRUPPI.items()):
        immagini = [np.asarray(Image.fromarray(leggi_rgb(os.path.join(cartella, n))).resize((256, 256)), dtype=float)
                    for n in elenca(cartella)[:50]]
        if immagini:
            asse.imshow(np.mean(immagini, axis=0).astype(np.uint8))
        asse.set_title(gruppo.replace("_", " "), fontsize=8)
        asse.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RISULTATI, "sovrapposizione_volti.png"), dpi=200)
    plt.close()
    print("  grafici salvati: istogramma_gan_eye_distance.png, sovrapposizione_volti.png")


if __name__ == "__main__":
    codice = 0
    try:
        main()
    except SystemExit as uscita:
        if uscita.code not in (None, 0):
            print(f"\nERRORE: {uscita.code}")
            codice = 1
    except BaseException:
        import traceback
        print("\nERRORE durante l'esecuzione. Copia il testo qui sotto e mandalo:\n")
        traceback.print_exc()
        codice = 1
    pausa()
    sys.exit(codice)
