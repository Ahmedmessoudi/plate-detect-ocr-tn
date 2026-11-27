# Design ALPR

Le design system local recommande « Trust & Authority + Conversion », avec un style Minimalism / Swiss pour un centre de supervision dense et lisible.

- Palette : bleu primaire `#2563EB`, fond `#F8FAFC`, alerte rouge `#DC2626`, CTA orange `#EA580C`.
- Typographie : Outfit pour les titres, Work Sans pour le corps.
- Mise en page : console Gradio en rapport de laboratoire académique, en-tête explicatif, état de service puis quatre volets (images, vidéo, liste de surveillance, alertes et historique).
- Sévérité : texte + libellé + icône ou bordure, jamais couleur seule.
- Accessibilité : contraste >= 4.5:1, focus visible, motion réduit, champs responsives.
- La console Gradio reprend cette palette et ces polices, dans une mise en page de rapport de laboratoire : contexte méthodologique, état du service et quatre volets de travail.
- Les modes Système, Clair et Sombre sont disponibles. La palette bascule pour préserver la lisibilité des cartes, tableaux et alertes dans les deux thèmes.
- L’adresse du service API n’est pas montrée dans la console ; elle est configurée via `ALPR_API_URL`.
- L'orange de conversion et les cartes de métriques décoratives ne sont pas repris. Le rouge reste réservé aux correspondances avec la liste de surveillance, toujours accompagné d'un libellé.
