# GANEyeDistance - replica per la tesi di laurea

Questo repository contiene lo script, i parametri e i risultati dell'esperimento descritto nel paragrafo 4.3 della tesi di laurea triennale

> Yari Caselli, *La verifica forense dell'autenticità dei contenuti digitali visivi nell'era della disinformazione e dell'intelligenza artificiale*, Università degli Studi di Milano.

Lo script replica su un piccolo dataset di prova il controllo della posizione degli occhi proposto da Yang, Singh e Menczer (2024) per individuare i volti generati da StyleGAN, la GANEyeDistance, e ne misura i falsi allarmi e i volti che sfuggono al controllo. Nella tesi è riportata solo la parte centrale del codice (Listato 4.1); qui si trovano il codice completo e tutti i dati necessari a ripetere l'esperimento.

## L'idea in breve

Le foto del dataset FFHQ, su cui è addestrato StyleGAN, sono state allineate e ritagliate in modo automatico, e il generatore riproduce questa regolarità: nei volti che crea gli occhi si trovano quasi sempre nello stesso punto dell'immagine. Per ogni immagine lo script:

1. apre la foto e cerca il volto con il rilevatore di dlib;
2. individua i cinque punti di riferimento del volto e prende come centro di ciascun occhio il punto a metà tra i suoi due angoli;
3. esprime la posizione dei due centri in proporzione alla larghezza e all'altezza dell'immagine;
4. somma le distanze dei due occhi dalla posizione attesa e divide per 2√2, così che il valore resti tra 0 e 1.

Se il risultato è minore di 0,02 l'immagine viene segnalata come sospetta. Se nell'immagine non c'è un volto o ce n'è più di uno, la GANEyeDistance vale 1 e l'immagine non viene segnalata. Posizione attesa e soglia sono quelle fissate dagli autori e non sono state tarate sul dataset di prova.

## Risultati

| Gruppo | Immagini valutate | Con un solo volto | Segnalate | % |
|---|---|---|---|---|
| 1 - volti StyleGAN | 200 | 200 | 200 | 100,0 |
| 2 - foto reali LFW | 200 | 186 | 0 | 0,0 |
| 3 - foto reali FFHQ allineate | 200 | 197 | 194 | 97,0 |
| 4 - volti StyleGAN ingranditi | 200 | 200 | 145 | 72,5 |

Il metodo segnala tutti i volti generati e nessuna foto di LFW, ma anche quasi tutte le foto reali di FFHQ, perché misura l'allineamento del volto e non la sua origine. Già un ingrandimento del 15-20% basta a far sfuggire una parte dei volti generati. La sensibilità alla soglia è in `risultati_yang/tabella_sensibilita.csv`, i valori di ogni singola immagine in `risultati_yang/risultati_per_immagine.csv`.

![Distribuzione della GANEyeDistance](risultati_yang/istogramma_gan_eye_distance.png)

## Contenuto del repository

```
analizza_occhi_yang.py      script completo
avvia_yang.bat              avvio su Windows (installa le librerie e lancia lo script)
requirements.txt            librerie Python necessarie
dataset/                    le 800 immagini di prova e i registri degli hash (vedi dataset/README.md)
modelli/                    modello di dlib a cinque punti usato nella tesi (se manca, lo script lo scarica)
risultati_yang/             risultati dell'esecuzione del 23/11/2026 usati nella tesi
```

I file in `risultati_yang/` sono quelli prodotti dall'esecuzione riportata nella tesi, senza modifiche. Lo script è identico alla versione che li ha prodotti.

## Come ripetere l'esperimento

1. Installare Python 3 (la tesi usa Python 3.14.0, dlib 20.0.1, OpenCV 5.0.0, NumPy 2.3.5).
2. Scaricare il repository (pulsante "Code" e poi "Download ZIP") ed estrarlo.
3. Su Windows fare doppio clic su `avvia_yang.bat`; su altri sistemi:

```
pip install -r requirements.txt
python analizza_occhi_yang.py
```

Lo script controlla prima gli hash delle immagini con il registro `dataset/registro_hash.csv`, crea il gruppo 4 se non esiste già, scarica il modello di dlib a cinque punti, calcola la GANEyeDistance per ogni immagine e salva tabelle, parametri e grafici nella cartella `risultati_yang`.

Il modello usato nella tesi è `shape_predictor_5_face_landmarks.dat`, scaricato da dlib.net, con hash SHA-256:

```
c4b1e9804792707d3a405c2c16a80a20269e6675021f64a41d30fffafbc41888
```

Se l'hash registrato in `risultati_yang/parametri.txt` dopo una nuova esecuzione è diverso, il modello non è lo stesso usato nella tesi.

## Limiti

Le immagini generate provengono tutte dalla prima versione di StyleGAN e sono ridotte a 256 × 256 pixel, l'ingrandimento centrato del gruppo 4 sposta gli occhi in modo più regolare di un ritaglio fatto a mano, e la posizione attesa è stata calcolata dagli autori su volti di generated.photos e non sullo stesso generatore usato qui. I numeri non sono quindi generalizzabili e servono a verificare in pratica i due problemi già descritti in letteratura: i falsi allarmi sulle foto reali allineate e i volti ingranditi che sfuggono al controllo (Ricker et al., 2024). Il metodo va usato soltanto come primo filtro, insieme ad altri controlli.

## Riferimenti

- Yang, K.-C., Singh, D., e Menczer, F. (2024). Characteristics and prevalence of fake social media profiles with AI-generated faces. *Journal of Online Trust and Safety*, 2(4). https://doi.org/10.54501/jots.v2i4.197
- Observatory on Social Media. fake_gan_accounts (implementazione degli autori, file `ganed/__init__.py`). https://github.com/osome-iu/fake_gan_accounts
- Ricker, J., Assenmacher, D., Holz, T., Fischer, A., e Quiring, E. (2024). AI-generated faces in the real world: A large-scale case study of Twitter profile images. *RAID '24*. https://doi.org/10.1145/3678890.3678922
- Karras, T., Laine, S., e Aila, T. (2019). A style-based generator architecture for generative adversarial networks. https://arxiv.org/abs/1812.04948
- NVIDIA. Flickr-Faces-HQ Dataset (FFHQ). https://github.com/NVlabs/ffhq-dataset
- Huang, G. B., Ramesh, M., Berg, T., e Learned-Miller, E. (2007). Labeled Faces in the Wild (Technical Report 07-49). University of Massachusetts, Amherst.
- King, D. E. dlib. http://dlib.net

## Licenza

Il codice è distribuito con licenza MIT (vedi `LICENSE`). La licenza MIT riguarda soltanto il codice: le immagini nella cartella `dataset` sono un piccolo sottoinsieme di dataset pubblicati da terzi, ridistribuito solo per permettere la verifica dei risultati della tesi, a fini di studio e non commerciali, e restano soggette alle licenze dei dataset di origine indicate in `dataset/README.md`.
