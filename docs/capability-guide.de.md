# Veridist: Funktionsleitfaden

[English](capability-guide.md) | [فارسی](capability-guide.fa.md) | [Deutsch](capability-guide.de.md)

Dieser Leitfaden beschreibt die praktische Grenze von **Veridist 2.5.0**: welche Daten das Paket annimmt, welches Ergebnis es liefert und wo die Unterstützung endet. Eine Funktion ist nur unter den genannten Daten- und Ausführungsbedingungen unterstützt.

## Ich möchte die Zeit bis zu einem Ereignis analysieren

Lebensdaueranalyse ist nicht auf Geräte beschränkt. Dieselbe Datenstruktur kann die Zeit bis zu Ausfall, Rückfall, Kreditausfall, erstem Versicherungsschaden, Kundenabwanderung, Konversion oder einem anderen klar definierten Ereignis beschreiben. Ein Datensatz ist rechtszensiert, wenn das Ereignis bis zum Beobachtungsstichtag nicht eingetreten ist.

| Bereich | Beispiel für ein exaktes Ereignis | Beispiel für Rechtszensierung |
| --- | --- | --- |
| Zuverlässigkeit und Fertigung | Ein Lager fiel nach 400 Stunden aus | Das Lager funktionierte nach 400 Stunden noch |
| Gesundheit und Überlebenszeitanalyse | Eine Wiederaufnahme erfolgte nach 30 Tagen | Bis Tag 30 war keine Wiederaufnahme erfolgt |
| Kredit und Versicherung | Ein Ausfall oder erster Schaden trat während der Nachbeobachtung ein | Bis zum Studienende trat kein Ausfall oder Schaden ein |
| Digitale Produkte | Ein Kunde wanderte ab oder konvertierte | Der Kunde blieb bis zum Stichtag ohne Ereignis aktiv |
| Betrieb | Eine Reparatur, Lieferung oder Dienstleistung wurde abgeschlossen | Der Vorgang war am Ende der Datenerhebung noch offen |

Veridist passt eine statistische Verteilung an diese beobachteten Zeiten an, wenn die aktuellen Modellannahmen und der Eingabevertrag gelten. **Exponential-MLE**, **Weibull-Minimum-MLE**, **Lognormal-MLE**, **Gamma-MLE**, **Normal-MLE** und **Rechts-Gumbel-MLE** sind für exakte und unabhängige Rechtszensierung verfügbar (die vier Lebensdauerfamilien mit fester Lage `loc=0`). Der UTF-8-CSV-Workflow ist bewusst enger: Er passt das ratenbasierte Exponentialmodell aus einem dokumentierten Zweispaltenformat an.

Betrugserkennung und Cybersicherheit stellen häufig eine andere Frage: Ist ein Betrag, Zeitabstand oder eine Latenz unter einer Referenzverteilung ungewöhnlich? Veridist kann für unterstützte Familien skalare Log-Dichte, Randwahrscheinlichkeit und Quantile berechnen, wenn vertretbare Parameter bereits vorliegen. Diese Werte können Signale in einem separat validierten Detektor sein; das Paket trainiert oder betreibt keinen vollständigen Betrugsklassifikator.

| Modell | Beschriebenes Verhalten | Eingabe |
| --- | --- | --- |
| Exponential | Konstante Ausfallrate über die Zeit | Striktes CSV, vorbereitete Python-Daten oder `veridist.scale` für große exakte Daten |
| Weibull-Minimum | Sinkende, konstante oder steigende Ausfallrate, abhängig von der Form | Vorbereitete Python-Daten oder `veridist.scale` für große exakte Daten |
| Lognormal | Positive Lebensdauern, deren Logarithmus einem Normalmodell folgt | Vorbereitete Python-Daten oder `veridist.scale` für große exakte Daten |
| Gamma | Positive Lebensdauern mit flexibler, rechtsschiefer Form | Vorbereitete Python-Daten oder `veridist.scale` für große exakte Daten |
| Normal | Reelle Messwerte um einen Mittelwert | Vorbereitete Python-Daten oder `veridist.scale` für große exakte Daten |
| Rechts-Gumbel | Reelle Maxima und andere Extremwerte | Vorbereitete Python-Daten oder `veridist.scale` für große exakte Daten |

Für den Einstieg über CSV steht nur das Exponentialmodell bereit. Die Datei muss UTF-8 sein und genau die zwei Spalten `time,event_observed` in dieser Reihenfolge enthalten. Die erste Spalte ist die Beobachtungsdauer. In der zweiten bedeutet `1`, dass der Ausfall beobachtet wurde, und `0`, dass bis zum Beobachtungsende kein Ausfall gesehen wurde. Veridist errät das Dateiformat nicht.

Die übrigen Familien verwenden typisierte Beobachtungsobjekte im Speicher: `ExactLifetime` und `RightCensoredLifetime` für die Lebensdauerfamilien, `ExactValue` und `RightCensoredValue` für Normal und Rechts-Gumbel; `fit(family, observations)` oder die Funktion der Familie passt sie an, und `lifetimes_from_arrays` und `values_from_arrays` erzeugen sie aus Array-Spalten. Jede Familie akzeptiert Häufigkeitsgewichte, und Weibull akzeptiert zusätzlich optional eine feste Form. Bei Erfolg gibt es eine endliche Schätzung, andernfalls einen typisierten statistischen oder Ausführungsfehler mit Ursache. Fehler beim Lesen einer Datei werden getrennt von statistischen Fehlern gemeldet. Der Abschluss einer Berechnung beweist nicht, dass ein Modell für die Daten angemessen ist.

## Was ist, wenn einige Geräte noch nicht ausgefallen sind?

Verwenden Sie `event_observed=0`, wenn ein Gerät beim Ende der Beobachtung noch nicht ausgefallen war. Das ist unabhängige Rechtszensierung: Die endgültige Lebensdauer ist unbekannt, aber sie ist länger als die beobachtete Zeit. Das aktuelle Verfahren setzt voraus, dass das Ende der Beobachtung unabhängig von der noch nicht beobachteten Ausfallzeit ist. Pumpen wegen Anzeichen eines unmittelbar bevorstehenden Ausfalls aus einer Studie zu nehmen, kann diese Annahme verletzen; Veridist kann sie nicht aus den Daten beweisen.

```mermaid
timeline
    title Zwei Beobachtungen der Pumpenlebensdauer
    0 Stunden : Beobachtung beginnt
    100 Stunden : Die erste Pumpe fiel aus
    100 Stunden : Die Beobachtung der zweiten Pumpe endete; ihr Ausfall wurde nicht beobachtet
```

Im Diagramm ist die Ausfallzeit der ersten Pumpe bekannt. Bei der zweiten wissen wir nur, dass sie mindestens 100 Stunden lief. Diese Information bleibt erhalten und fließt in den Fit ein.

Links- und Intervallzensierung sowie Trunkierung gehören nicht zum aktuellen Umfang.

## Welches Ergebnis erhalte ich?

Ein Fit enthält geschätzte Parameter, Diagnosen und die Annahmen der Berechnung. Für endliche Stichproben — einschließlich rechtszensierter Lebensdauer-Beobachtungen für die Lebensdauerfamilien — unterstützt Veridist außerdem **Monte-Carlo-KS/AD/CvM mit erneuter Anpassung** für jede der sechs Familien, AIC/BIC, eine Kalibrierungsübersicht und eine angemessenheitsgesteuerte Auswahl zwischen Familien (`assess_families`). Gewählt wird der Kandidat mit dem kleinsten AIC, der die definierte Angemessenheitsprüfung besteht; andernfalls lautet das Ergebnis `NONE_ADEQUATE`. Ein Kandidat, der besteht, wurde nicht verworfen, ist damit aber nicht das wahre Modell, und eine Familie, deren Anpassung an die beobachtete Stichprobe scheitert, wird mit ihrem Fehlercode aufgeführt und erhält nie einen p-Wert. Dies ist keine Rangfolge über die verglichenen Familien hinaus.

Jede erfolgreiche Anpassung kann außerdem die Unsicherheit ihrer Schätzung mit `result.uncertainty()` angeben: Standardfehler und Kovarianz, Wald-, Profil-Likelihood- und (für unzensierte Exponentialdaten) exakte Konfidenzintervalle sowie Mittelwert, Quantile (B-Lebensdauern) und Überlebenswahrscheinlichkeit mit Intervallen. Das sind Großstichprobenergebnisse, die unabhängige Rechtszensierung voraussetzen; ist die Informationsmatrix singulär oder wurde ein Weibull-Formparameter festgelegt, ist das Ergebnis ein Wert `UncertaintyUnavailable` mit Begründung statt Zahlen.

## Was kann ich außer dem Fit berechnen?

Alle sechs Familien (Exponential, Normal, Gamma, Weibull-Minimum, Lognormal und Rechts-Gumbel) unterstützen Log-Dichte (`logpdf`), CDF, Überlebensfunktion, Quantile (`ppf`) und vom Aufrufer gesteuerte Zufallsstichproben über eine einheitliche Aufrufform, auf Skalaren und numpy-Arrays. Arrays werden gebroadcastet; `cdf`, `sf` und `ppf` nutzen für alle sechs Familien numpy-native Kerne und stimmen bitgenau mit skalaren Aufrufen überein, während `logpdf` von Normal, Lognormal und Gamma weiterhin Element für Element auswertet und bei sehr großen Arrays langsam ist. Rechtszensierte Likelihood-Terme lassen sich blockweise mit `reduce_lifetime_log_likelihood_chunks` und `reduce_value_log_likelihood_chunks` reduzieren.

## Was geschieht bei großen Daten oder einer Unterbrechung?

Vom Aufrufer bereitgestellte Datenblöcke können nacheinander reduziert werden. Erfolgreiche binary64-Log-Dichtewerte verwenden einen festen O(1)-Reduktionszustand mit einer abschließenden binary64-Rundung. Das ist keine allgemeine Aussage zu RSS oder Durchsatz.

Erhaltene Nachweise decken den strikten exponentiellen CSV-Pfad mit 10 Tausend, 100 Tausend und 1 Million Zeilen sowie mehreren Chunk-Größen ab, gemessen am 2026-10-21 auf Linux- und Windows-Runnern. Sie beschreiben genau diese Läufe, nicht Geschwindigkeit oder Speicherverbrauch jedes Rechners und Datensatzes.

Für exakte Daten, die nicht in den Speicher passen, passt `veridist.scale` jede der sechs Familien an Parquet-, Arrow-, Polars-, DuckDB- oder numpy-Quellen in begrenzten Stapeln an; die exponential Familie passt zusätzlich unabhängige rechtszensierte Beobachtungen über die Statusspalte der Quelle an (0 = unabhängige Rechtszensierung, 1 = exaktes Ereignis; seit 2.4.0). Die Schätzung hängt weder von der Stapelgröße noch vom Partitionslayout, vom Executor oder vom Punkt ab, an dem ein unterbrochener Lauf fortgesetzt wurde: Innerhalb einer numerischen Umgebung ist das Ergebnis bitgleich, über Umgebungen hinweg stimmt es nur im Rahmen des Rundungsfehlers von `log`, `exp` und `pow` der Plattform überein. SQLite-Checkpoints auf Partitionsebene unterstützen Fortsetzen und inkrementelle Anpassung auf einem Host; es gibt keine verteilte Ausführung. Linkszensierung und Intervallzensierung, Gewichte und Trunkierung werden im großen Maßstab weiterhin nicht unterstützt. Erhaltene Messungen von `veridist.scale`, bis zu 1 Milliarde Zeilen unter Linux und 100 Millionen unter Windows, beschreiben nur genau diese Läufe, nicht Geschwindigkeit oder Speicherverbrauch Ihres Rechners und Ihrer Daten. Siehe den [Leitfaden für große Datenmengen](../python/docs/source/large-data.md).

Für kompatible exponentielle Reduktionen kann ein lokaler SQLite-Checkpoint den Zustand nach einer Unterbrechung bewahren. Vor dem Fortsetzen prüft Veridist Quellrevision, Prüfsumme, Checkpoint-Generation und verarbeitete Bereiche. Dauerhafte Wiederaufnahme ist auf einen Host und sein lokales Dateisystem begrenzt; sie ist keine verteilte Ausführung.

Diese Prüfung ist unabhängig von einer einfacheren Absicherung innerhalb eines einzelnen CSV-Lesevorgangs: Veridist vergleicht die vom Betriebssystem gemeldete Identität der Datei -- Gerät, Inode, Größe und letzte Änderungszeit -- unmittelbar vor und nach diesem Lesevorgang. Das erkennt viele versehentliche Änderungen, ist aber kein Inhalts-Hash; ein Überschreiben an Ort und Stelle, das diese vier Werte unverändert lässt, wird dadurch nicht erkannt.

## Was wird noch nicht unterstützt?

Die aktuelle Version unterstützt keine Kovariaten wie Temperatur oder Druck, analytischen Gewichte, freien Lageparameter, Rechtszensierung in der Engine für große Daten, Quelladapter über die mitgelieferten hinaus, verteilte Checkpoints oder Bootstrap-Stabilität der Auswahl. Anpassungsgütetests und Modellauswahl decken rechtszensierte Lebensdauer-Beobachtungen für die Lebensdauerfamilien ab; Linkszensierung und Intervallzensierung bleiben dort nicht unterstützt. Die vollständige Grenze steht unter [bekannte Grenzen](../python/KNOWN_LIMITS.de.md), und beim Umstieg von Version 1.0 hilft die [Migrationsanleitung](../python/docs/migration-2.0.md).

## Wie wird die Codequalität geprüft?

Ergebnisse werden mit unabhängigen Referenzen verglichen. Tests decken ungültige Eingaben, Grenzfälle, Unterbrechung und Wiederaufnahme ab und laufen auf Python 3.11 bis 3.14. Das Qualitäts-Gate verlangt mindestens 95 % globale Zeilen- und Zweigabdeckung sowie strengere Schwellen für numerische Module. Kritischer statistischer Code durchläuft zusätzlich ein fail-closed Mutation-Gate. Die Abdeckungszahl ist eine Annahmebedingung, keine Aussage über einen aktuellen Prozentsatz; Geschwindigkeits- und Speichernachweise gelten nur für die getesteten Daten, Umgebung und Revision.

<details>
<summary>Technische Details zur genaueren Prüfung</summary>

Alle sechs Fit-Modelle verwenden Maximum-Likelihood-Schätzung; die vier Lebensdauermodelle mit fester Lage null, Normal und Rechts-Gumbel schätzen ihre Lage. Exponential schätzt nur die Rate; Weibull und Gamma schätzen Form und Skala; Lognormal schätzt logarithmische Lage und Skala; Normal schätzt Mittelwert und Standardabweichung; Rechts-Gumbel schätzt Lage und Skala. Häufigkeitsgewichte bedeuten wiederholte Beobachtungen und werden von jeder Familie unterstützt; sie unterscheiden sich von analytischen Gewichten. Ein numerisches Scheitern wird als `OPTIMIZER_EXHAUSTED` gemeldet; ein Ergebnis, das nur am Rand des zulässigen Suchbereichs liegt, wird anstelle einer konvergierten Schätzung als `BOUNDARY_SOLUTION` gemeldet, und eine Stichprobe, für die keine Maximum-Likelihood-Schätzung existiert (zum Beispiel wenn alle beobachteten exakten Zeiten identisch sind), wird als `DEGENERATE_SAMPLE` gemeldet.

Die Anpassungsgüteprüfung jeder Familie berichtet angeforderte, erfolgreiche und fehlgeschlagene Neuanpassungen sowie Monte-Carlo-Unsicherheit. Eine gescheiterte Neuanpassung wird gezählt und nicht wiederholt; scheitert die Anpassung an die beobachtete Stichprobe, endet die Prüfung mit dem Fehlercode statt mit einem p-Wert. Eine rechtszensierte Stichprobe läuft über die zensierte Zelle: Jeder Wiederholungsdurchlauf erzeugt den zensierten Null aus dem Design neu und vergleicht Kaplan-Meier-Diskrepanz-Statistiken. Sie bestimmen die Zufallszahlenfolge selbst; derselbe Seed reproduziert dasselbe Experiment. Der Aufwand ist die Zahl der Wiederholungen mal dem Aufwand einer Anpassung, und der Kalibrierungsnachweis ist nur eine Simulation mit festem Seed auf einem deklarierten Gitter. Die Stream-Anzahl hat eine explizite vorzeichenlose 64-Bit-Grenze. Tests decken Unterbrechung, Wiederholung, Beschädigung, konkurrierenden Zugriff und Abbruch ab.

Messwerte gelten nur für Adapter, Familie, Arbeitslast, Plattform, Python-Version, Chunk-Grenze und Kandidaten-SHA, die tatsächlich getestet wurden. Nicht unterstützte Kombinationen scheitern ausdrücklich. Das strikte CSV-Beispiel und gerenderte persische RTL-Seiten sind ausführbare CI-Verträge.

</details>

## Fachbegriffe

1. **Verteilungsanpassung:** Schätzung der Parameter eines Verteilungsmodells aus Daten.
2. **Rechtszensierung:** Das Ereignis wurde bis zum Beobachtungsende nicht gesehen; seine endgültige Zeit ist unbekannt.
3. **Modellangemessenheit:** Ob Annahmen und Form eines Modells für Daten und Zweck akzeptabel sind.
4. **Angemessenheitsprüfung:** Die festgelegte statistische Prüfung zur Annahme oder Ablehnung eines Kandidaten.
5. **AIC:** Vergleicht Modelle anhand Anpassungsgüte und Parameterzahl; kleiner ist nur unter den verglichenen Modellen besser.
6. **Verteilungsfamilien:** Wahrscheinlichkeitsverteilungen mit unterschiedlichen Formen und Anwendungen; mit Dichte-, CDF-, Überlebens-, Quantil-, Stichproben- und Fit-Operationen.
7. **Log-Dichte:** Logarithmus der relativen Plausibilität einer Beobachtung unter dem Modell für numerisch stabile Berechnungen.
8. **Quantil:** Schwellenwert, unter dem ein festgelegter Anteil der Modellwahrscheinlichkeit liegt.
9. **Streaming-Reduktion:** Verarbeitung aufeinanderfolgender Datenblöcke, ohne die gesamte Eingabe im Speicher zu halten.
10. **Kompatible Exponentialberechnung:** Lauf mit demselben Quellen-, Modell- und Reduktionsvertrag, der gespeicherten Zustand fortsetzen kann.
11. **SQLite:** Kleine dateibasierte Datenbank auf demselben Rechner.
12. **Quellrevision:** Kennung, die zeigt, dass sich die Eingabe seit dem Speichern nicht geändert hat.
13. **Prüfsumme:** Aus gespeicherten Informationen berechneter Wert zur Erkennung unbeabsichtigter Änderung oder Beschädigung.
14. **Checkpoint-Generation:** Fortlaufende Version des gespeicherten Zustands, die unvereinbare gleichzeitige Aktualisierungen verhindert.
15. **Verarbeitete Bereiche:** Eingabepositionen, die bereits erfolgreich berechnet wurden.
16. **Testabdeckung:** Anteil ausführbarer Zeilen und Entscheidungspfade, die Tests ausführen.
17. **Maximum-Likelihood-Schätzung und feste Lage null:** Parameter maximieren die Datenwahrscheinlichkeit; das Modell kann nicht horizontal verschoben werden.
18. **Modellparameter:** Exponential verwendet Rate, Weibull und Gamma Form und Skala, Lognormal logarithmische Lage und Skala, Normal Mittelwert und Standardabweichung, Rechts-Gumbel Lage und Skala.
19. **Häufigkeitsgewichte:** Anzahl der Wiederholungen einer Beobachtung, verschieden von analytischen Gewichten.
20. **Numerisches Scheitern:** Gleitkomma- oder Konvergenzgrenzen verhindern ein vertrauenswürdiges Ergebnis.
21. **KS/AD/CvM:** Drei Anpassungstests, die auf unterschiedliche Abweichungen zwischen Daten und Modell reagieren.
22. **BIC:** Modellvergleichskriterium, das zusätzliche Parameter stärker bestraft.
23. **Seed:** Anfangswert, mit dem dieselbe Zufallszahlenfolge reproduzierbar wird.
24. **binary64:** Übliches 64-Bit-Rechnerformat für Gleitkommazahlen.
25. **Vorzeichenlose Ganzzahlgrenze:** Größte vom Vertrag erlaubte Beobachtungszahl, ohne negative Werte in 64 Bit dargestellt.
26. **Links- und Intervallzensierung:** Ein Ereignis trat vor einem Zeitpunkt oder in einem Intervall auf, ohne genaue Zeit.
27. **Trunkierung:** Aufnahme einer Beobachtung hängt vom Überschreiten einer Bedingung oder Schwelle ab.
28. **Kovariaten:** Variablen wie Temperatur oder Druck, die mit der Lebensdauer zusammenhängen können.
29. **Analytische Gewichte:** Gewichte, die Bedeutung oder Präzision einer Beobachtung ändern, nicht ihre Wiederholungszahl.
30. **Freie Lage:** Geschätzter Parameter, der eine Verteilung entlang der Zeitachse verschiebt.
31. **Bootstrap:** Wiederholtes Ziehen aus den Daten zur Beurteilung der Ergebnisstabilität.

[Zurück zum Hauptleitfaden](../README.de.md)
