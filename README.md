# GANEyeDistance - replica per la tesi di laurea

Script e dati dell'esperimento descritto nel paragrafo 4.3 della mia tesi di laurea triennale, "La verifica forense dell'autenticità dei contenuti digitali visivi nell'era della disinformazione e dell'intelligenza artificiale", Università degli Studi di Milano.

Lo script applica a un dataset di prova la GANEyeDistance di Yang, Singh e Menczer (2024), un controllo sulla posizione degli occhi pensato per riconoscere i volti generati da StyleGAN. Nella tesi è riportata solo la funzione principale (Listato 4.1); il repository contiene il codice completo, le immagini usate e i risultati.

## Metodo

Le immagini di FFHQ, il dataset su cui è addestrato StyleGAN, sono allineate in modo automatico, e per questo nei volti generati gli occhi cadono quasi sempre nello stesso punto dell'immagine. Seguendo l'implementazione degli autori, per ogni immagine lo script cerca il volto con il rilevatore di dlib, ricava il centro di ciascun occhio dal modello a cinque punti (punto medio tra i due angoli), normalizza le coordinate rispetto a larghezza e altezza dell'immagine e calcola la somma delle distanze dei due occhi dalla posizione attesa, divisa per 2 volte la radice di 2.

Un'immagine è segnalata come sospetta se il valore è minore di 0,02. Se non viene trovato alcun volto, o ne viene trovato più di uno, il valore è 1 e l'immagine non è segnalata. La posizione attesa e la soglia sono quelle indicate dagli autori e non sono state modificate.

## Risultati

| Gruppo | Immagini valutate | Con un solo volto | Segnalate | % |
|---|---|---|---|---|
| 1 - volti StyleGAN | 200 | 200 | 200 | 100,0 |
| 2 - foto reali LFW | 200 | 186 | 0 | 0,0 |
| 3 - foto reali FFHQ allineate | 200 | 197 | 194 | 97,0 |
| 4 - volti StyleGAN ingranditi | 200 | 200 | 145 | 72,5 |

Nei gruppi 2 e 3 le immagini segnalate sono falsi allarmi; nel gruppo 4 sono errori le immagini non segnalate. Il metodo riconosce tutti i volti generati e nessuna foto di LFW, ma segnala anche quasi tutte le foto reali di FFHQ, dato che misura l'allineamento del volto e non la sua origine. Un ingrandimento del 15-20% è sufficiente perché una parte dei volti generati non venga segnalata. I valori delle singole immagini sono in `risultati_yang/risultati_per_immagine.csv`, i risultati con soglie diverse in `risultati_yang/tabella_sensibilita.csv`.

![Distribuzione della GANEyeDistance](risultati_yang/istogramma_gan_eye_distance.png)

## Contenuto

```
analizza_occhi_yang.py      script
avvio_rapido_windows.bat    avvio facoltativo su Windows
requirements.txt            librerie necessarie
dataset/                    800 immagini di prova e registri degli hash (vedi dataset/README.md)
modelli/                    modello dlib a cinque punti
risultati_yang/             risultati dell'esecuzione del 23/11/2026 riportata nella tesi
```

## Esecuzione

Per la tesi sono stati usati Python 3.14.0, dlib 20.0.1, OpenCV 5.0.0 e NumPy 2.3.5. Lo script si esegue con:

```
pip install -r requirements.txt
python analizza_occhi_yang.py
```

Il primo comando installa le librerie non incluse in Python (dlib, OpenCV, NumPy, Pillow e matplotlib). Per comodità ho aggiunto anche `avvio_rapido_windows.bat`, che su Windows fa le stesse operazioni con un doppio clic: controlla che Python sia installato, installa le librerie e avvia lo script.

Lo script verifica gli hash delle immagini con `dataset/registro_hash.csv`, crea il gruppo 4 se non è presente, scarica il modello di dlib se manca, calcola la GANEyeDistance e salva tabelle, parametri e grafici in `risultati_yang`. Il modello usato nella tesi è `shape_predictor_5_face_landmarks.dat` (dlib.net), con SHA-256:

```
c4b1e9804792707d3a405c2c16a80a20269e6675021f64a41d30fffafbc41888
```

L'hash del modello viene riportato anche in `risultati_yang/parametri.txt`, così da poter verificare che sia lo stesso.

## Limiti

I volti generati provengono tutti dalla prima versione di StyleGAN e sono ridotti a 256x256 pixel; l'ingrandimento del gruppo 4 è centrato e quindi più regolare di un ritaglio manuale; la posizione attesa è stata calcolata dagli autori su volti di generated.photos, non sul generatore usato qui. I risultati non sono generalizzabili, ma confermano i due problemi già segnalati in letteratura (Ricker et al., 2024): i falsi allarmi sulle foto reali allineate e i volti ingranditi non riconosciuti. Il metodo è utilizzabile solo come primo filtro, insieme ad altri controlli.

## Riferimenti

- Yang, K.-C., Singh, D., e Menczer, F. (2024). Characteristics and prevalence of fake social media profiles with AI-generated faces. *Journal of Online Trust and Safety*, 2(4). https://doi.org/10.54501/jots.v2i4.197
- Observatory on Social Media. fake_gan_accounts (file `ganed/__init__.py`). https://github.com/osome-iu/fake_gan_accounts
- Ricker, J., Assenmacher, D., Holz, T., Fischer, A., e Quiring, E. (2024). AI-generated faces in the real world: A large-scale case study of Twitter profile images. *RAID '24*. https://doi.org/10.1145/3678890.3678922
- Karras, T., Laine, S., e Aila, T. (2019). A style-based generator architecture for generative adversarial networks. https://arxiv.org/abs/1812.04948
- NVIDIA. Flickr-Faces-HQ Dataset (FFHQ). https://github.com/NVlabs/ffhq-dataset
- Huang, G. B., Ramesh, M., Berg, T., e Learned-Miller, E. (2007). Labeled Faces in the Wild (Technical Report 07-49). University of Massachusetts, Amherst.
- King, D. E. dlib. http://dlib.net

## Licenza

Il codice è distribuito con licenza MIT (vedi `LICENSE`). La licenza non si applica alle immagini in `dataset/`, che sono un sottoinsieme di dataset di terzi, ridistribuito a soli fini di studio per consentire la verifica dei risultati, e restano soggette alle licenze originali indicate in `dataset/README.md`.
