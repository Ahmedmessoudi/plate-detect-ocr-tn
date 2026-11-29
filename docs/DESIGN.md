# Design ALPR

Le design system (skill ui-ux-pro-max) recommande « Trust & Authority + Conversion », avec un style Minimalism / Swiss pour un centre de supervision dense et lisible.

- Palette : bleu primaire `#2563EB`, fond `#F8FAFC`, alerte rouge `#DC2626`, CTA orange `#EA580C`.
- Typographie : Outfit pour les titres, Work Sans pour le corps.
- Mise en page : console Gradio en rapport de laboratoire académique, en-tête (logo, actualisation, thème), barre d'état du service puis cinq onglets : analyse par image, analyse vidéo, liste de surveillance, journal des alertes, architecture & diagnostic.
- Sévérité : texte + libellé + icône ou bordure, jamais couleur seule.
- Accessibilité : contraste >= 4.5:1, focus visible, motion réduit, champs responsives.
- La console Gradio reprend cette palette et ces polices, dans une mise en page de rapport de laboratoire : état du service et cinq onglets de travail.
- Les modes Système, Clair et Sombre sont disponibles. La palette bascule pour préserver la lisibilité des cartes, tableaux et alertes dans les deux thèmes.
- L’adresse du service API n’est pas montrée dans la console ; elle est configurée via `ALPR_API_URL`.
- L'orange de conversion et les cartes de métriques décoratives ne sont pas repris. Le rouge reste réservé aux correspondances avec la liste de surveillance, toujours accompagné d'un libellé.
- Une alerte (véhicule de la liste de surveillance) affiche un bandeau rouge et déclenche une sirène (`data/audio/`), une seule fois par plaque suspecte en vidéo.
- Les plaques standard s'affichent comme sur la plaque physique : « 153 تونس 8783 » (isolats bidi).
