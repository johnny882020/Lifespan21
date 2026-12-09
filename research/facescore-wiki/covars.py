"""Fixed occupation (Wikidata P106) and citizenship-region (P27) groupings, shared by exploration E1 and
Amendment 1g of the test evaluation. Copied verbatim from explore/explore_clip.py."""
import re

OCC = [("military", r"soldier|military|army|officer|general|admiral|naval|air force|marine|pilot"),
       ("athlete", r"player|athlete|footballer|cricketer|boxer|wrestler|cyclist|runner|swimmer|skier|racing|driver|"
                   r"jockey|golfer|coach|sport|olymp|rower|tennis|hockey|basketball|baseball|skater|gymnast|fencer|"
                   r"sprinter|jumper|thrower|canoeist|sailor|climber|mountaineer|referee|martial"),
       ("politician", r"politic|diplomat|minister|senator|mayor|governor|judge|civil servant|monarch|president|"
                      r"legislator|statesperson|aristocrat|noble|royal"),
       ("religious", r"priest|bishop|cleric|rabbi|imam|theolog|monk|nun|pastor|missionary|religious|catholic"),
       ("actor", r"actor|actress|comedian|television presenter|model|dancer|film director|presenter|entertainer|"
                 r"film producer|screenwriter|director"),
       ("musician", r"musician|singer|composer|guitarist|pianist|drummer|conductor|rapper|songwriter|violinist|"
                    r"record producer|organist|bassist|disc jockey"),
       ("visual_artist", r"painter|sculptor|photographer|artist|architect|illustrator|designer|cartoonist"),
       ("writer", r"writer|journalist|poet|novelist|author|editor|playwright|translator|essayist|columnist|critic"),
       ("academic", r"scientist|professor|physician|historian|economist|mathematician|physicist|chemist|biologist|"
                    r"engineer|philosopher|researcher|university teacher|academic|surgeon|psychologist|linguist|"
                    r"astronomer|botanist|geologist|sociologist|anthropolog|archaeolog|lecturer|teacher"),
       ("business_law", r"businessperson|entrepreneur|lawyer|banker|executive|manager|industrialist|"
                        r"merchant|investor|accountant|attorney|jurist")]
REG = {"north_america": ["United States of America", "Canada"],
       "uk_ireland": ["United Kingdom", "Ireland", "United Kingdom of Great Britain and Ireland", "Kingdom of Great Britain"],
       "western_europe": ["France", "Germany", "Netherlands", "Belgium", "Switzerland", "Austria", "Luxembourg",
                          "West Germany", "Kingdom of the Netherlands", "German Reich", "Kingdom of Prussia",
                          "Nazi Germany", "Weimar Republic", "Liechtenstein", "Monaco"],
       "southern_europe": ["Italy", "Spain", "Portugal", "Greece", "Malta", "Kingdom of Italy", "Cyprus", "San Marino",
                           "Andorra"],
       "nordic": ["Sweden", "Norway", "Denmark", "Finland", "Iceland"],
       "eastern_europe": ["Poland", "Russia", "Soviet Union", "Czech Republic", "Czechoslovakia", "Hungary", "Romania",
                          "Ukraine", "Bulgaria", "Serbia", "Croatia", "Slovenia", "Slovakia", "Yugoslavia", "Belarus",
                          "Lithuania", "Latvia", "Estonia", "Bosnia and Herzegovina", "North Macedonia", "Albania",
                          "Moldova", "East Germany", "Russian Empire", "Austria-Hungary", "Georgia", "Armenia",
                          "Montenegro", "Kosovo", "Azerbaijan", "Kingdom of Yugoslavia", "Polish People's Republic",
                          "Socialist Federal Republic of Yugoslavia", "Second Polish Republic"],
       "latin_america": ["Brazil", "Argentina", "Mexico", "Chile", "Colombia", "Peru", "Uruguay", "Venezuela", "Cuba",
                         "Ecuador", "Paraguay", "Bolivia", "Costa Rica", "Puerto Rico", "Dominican Republic",
                         "Jamaica", "Trinidad and Tobago", "Panama", "Guatemala", "Honduras", "El Salvador",
                         "Nicaragua", "Haiti"],
       "asia": ["Japan", "India", "People's Republic of China", "China", "South Korea", "Israel", "Turkey", "Iran",
                "Pakistan", "Philippines", "Indonesia", "Thailand", "Malaysia", "Singapore", "Taiwan", "Vietnam",
                "Republic of China", "Bangladesh", "Sri Lanka", "Lebanon", "Iraq", "Saudi Arabia", "Kazakhstan",
                "Uzbekistan", "Hong Kong", "Syria", "Jordan", "Nepal", "Afghanistan", "Mongolia", "North Korea",
                "Egypt", "United Arab Emirates", "Qatar", "Kuwait", "Empire of Japan", "Ottoman Empire",
                "Mandatory Palestine", "Palestine"]}
C2R = {c: r for r, cs in REG.items() for c in cs}


def occ_group(cov, q):
    labels = [l.lower() for _, l in cov[q]["occ"] if l]
    if not labels:
        return "missing"
    for g, pat in OCC:
        if any(re.search(pat, l) for l in labels):
            return g
    return "other"


def region(cov, q):
    cs = [l for _, l in cov[q]["country"] if l]
    if not cs:
        return "missing"
    for c in cs:
        if c in C2R:
            return C2R[c]
    return "other"
