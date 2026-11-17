"""Script to generate a rich, universally understandable Travel & Airlines corpus.

Generates:
- data/corpus.jsonl: ~120 rich, realistic travel & airline documents.
- data/queries.jsonl: ~60 realistic benchmark queries (lexical, semantic, hybrid).
"""

import json
from pathlib import Path

TRAVEL_SPECS = [
    # --- AIRLINES & BAGGAGE ---
    {
        "id_prefix": "DOC-AIR-RYANAIR",
        "domain": "airlines_baggage",
        "code": "RYANAIR-BAG-402025",
        "title": "Ryanair Cabin Baggage Policy and Priority Boarding Allowance",
        "text": (
            "Ryanair Baggage Regulation Policy RYANAIR-BAG-402025: All passengers are entitled to "
            "bring one small personal bag on board for free. This bag must not exceed 40 x 20 x 25 cm "
            "and must fit entirely under the seat in front of you. Passengers who purchase Priority "
            "and 2 Cabin Bags are allowed to bring an additional 10 kg wheeled trolley bag into the "
            "overhead locker with maximum dimensions of 55 x 40 x 20 cm. Oversized personal bags "
            "at the departure gate incur a gate baggage fee of €45.99 to €70.00 and are tagged for "
            "the aircraft cargo hold."
        ),
        "lexical_q": "What are the exact dimensions for Ryanair free small personal bag under RYANAIR-BAG-402025?",
        "semantic_q": "How big can my backpack be on a cheap Ryanair flight without paying extra fees?",
        "hybrid_q": "Ryanair free underseat bag size limits and priority 10kg trolley dimensions",
    },
    {
        "id_prefix": "DOC-AIR-EASYJET",
        "domain": "airlines_baggage",
        "code": "EASYJET-CABIN-453620",
        "title": "EasyJet Hand Luggage Rules and Large Cabin Bag Add-on",
        "text": (
            "EasyJet Hand Luggage Guidelines EASYJET-CABIN-453620: Every traveler may bring one small "
            "cabin bag on board for free, with maximum dimensions of 45 x 36 x 20 cm (including handles "
            "and wheels) and weighing up to 15 kg. It must fit under the seat in front. Customers booking "
            "an Up Front or Extra Legroom seat, or paying for a Large Cabin Bag, can also bring a bag "
            "up to 56 x 45 x 25 cm into the overhead locker. EasyJet strictly enforces these dimensions "
            "with sizing frames at the boarding gate."
        ),
        "lexical_q": "What is the maximum size for an easyJet free underseat bag under EASYJET-CABIN-453620?",
        "semantic_q": "Can I bring a carry-on suitcase for free on an easyJet flight?",
        "hybrid_q": "easyJet cabin baggage dimensions and 15kg weight allowance rules",
    },
    {
        "id_prefix": "DOC-AIR-AIRFRANCE-PET",
        "domain": "airlines_baggage",
        "code": "AF-PET-CABIN-8KG",
        "title": "Air France Policy for Traveling with Pets in the Passenger Cabin",
        "text": (
            "Air France Animal Transport Specification AF-PET-CABIN-8KG: Cats and small dogs are "
            "authorized to travel inside the passenger cabin provided their total weight, including "
            "the transport bag or carrier, does not exceed 8 kg (17.6 lbs). The carrier must be a "
            "flexible, ventilated closed bag with dimensions not exceeding 46 x 28 x 24 cm so that "
            "it fits underneath the passenger seat. Animals must be at least 15 weeks old, have an "
            "up-to-date European Pet Passport, microchip identification, and a valid rabies vaccine "
            "administered at least 21 days prior to travel. Hard plastic crates are prohibited in the cabin."
        ),
        "lexical_q": "What is the maximum allowed weight for a pet in cabin on Air France under AF-PET-CABIN-8KG?",
        "semantic_q": "Can I bring my pet cat with me on my seat during an Air France flight?",
        "hybrid_q": "Air France cat in cabin weight limit 8kg and carrier bag size",
    },
    {
        "id_prefix": "DOC-AIR-AIRFRANCE-BAG",
        "domain": "airlines_baggage",
        "code": "AF-CABIN-12KG-STANDARD",
        "title": "Air France Economy Class Standard Hand Baggage and Personal Accessory",
        "text": (
            "Air France Baggage Regulation AF-CABIN-12KG-STANDARD: In the Economy cabin, travelers "
            "can take 1 hand baggage item measuring at most 55 x 35 x 25 cm plus 1 personal accessory "
            "(such as a handbag, laptop briefcase, or small backpack) measuring at most 40 x 30 x 15 cm. "
            "The combined total weight of both items must not exceed 12 kg (26.4 lbs). Liquids, aerosols, "
            "and gels must be in containers of 100 ml or less placed inside a single transparent, "
            "resealable plastic bag of maximum 1 liter capacity."
        ),
        "lexical_q": "What is the total combined weight allowed for hand luggage on Air France Economy under AF-CABIN-12KG-STANDARD?",
        "semantic_q": "How many bags and how heavy can my carry-on luggage be on Air France?",
        "hybrid_q": "Air France economy 12kg carry-on and personal accessory liquid rules",
    },
    {
        "id_prefix": "DOC-AIR-EMIRATES",
        "domain": "airlines_baggage",
        "code": "EK-BAGGAGE-WEIGHT-30KG",
        "title": "Emirates Checked Luggage Allowance and Complimentary Dubai Stopover",
        "text": (
            "Emirates Long-Haul Baggage Policy EK-BAGGAGE-WEIGHT-30KG: Emirates operates a weight "
            "concept allowance for most worldwide routes. Economy Flex Plus passengers receive up to "
            "35 kg of checked luggage, Economy Flex receives 30 kg, and Economy Special receives 20 kg. "
            "No single bag may weigh more than 32 kg due to international airport baggage handling safety "
            "regulations. Passengers with a layover in Dubai between 10 and 24 hours can benefit from "
            "the Dubai Connect program, which provides complimentary hotel accommodation, airport "
            "transfers, and meals."
        ),
        "lexical_q": "What is the maximum weight for a single checked bag on Emirates under EK-BAGGAGE-WEIGHT-30KG?",
        "semantic_q": "Does Emirates give you a free hotel room if you have a long overnight layover in Dubai?",
        "hybrid_q": "Emirates economy 30kg checked baggage rules and Dubai Connect free hotel",
    },

    # --- PASSENGER RIGHTS & DELAYS ---
    {
        "id_prefix": "DOC-LAW-EU261",
        "domain": "passenger_rights",
        "code": "EU261-COMPENSATION-600",
        "title": "European Union Regulation EC 261/2004 Flight Delay and Cancellation Rights",
        "text": (
            "Statutory Directive EU261-COMPENSATION-600: Under European Regulation EC 261/2004, airline "
            "passengers are legally entitled to monetary compensation if their flight arrives at the "
            "final destination 3 hours or more late, or if cancelled less than 14 days before departure. "
            "Compensation amounts are standardized: €250 for flights under 1,500 km; €400 for flights "
            "between 1,500 km and 3,500 km; and €600 for flights exceeding 3,500 km. Airlines are exempt "
            "from financial compensation only if they prove the delay was caused by extraordinary "
            "circumstances that could not have been avoided, such as volcanic ash, severe storm closures, "
            "or air traffic control strikes. Airline technical faults do not qualify as extraordinary."
        ),
        "lexical_q": "What are the exact statutory compensation amounts under regulation EU261-COMPENSATION-600?",
        "semantic_q": "How much money can I get back if my flight was delayed by 4 hours in Europe?",
        "hybrid_q": "EU 261 flight delay compensation 600 euros and technical fault rules",
    },
    {
        "id_prefix": "DOC-LAW-LOST-BAG",
        "domain": "passenger_rights",
        "code": "MONTREAL-CONV-BAGGAGE-1288",
        "title": "Montreal Convention Compensation for Delayed, Damaged or Lost Luggage",
        "text": (
            "International Aviation Treaty MONTREAL-CONV-BAGGAGE-1288: The Montreal Convention governs "
            "airline liability for lost, damaged, or delayed checked luggage on international flights. "
            "The maximum liability limit is capped at 1,288 Special Drawing Rights (SDR), approximately "
            "€1,600 or $1,750 USD per passenger. If your luggage is delayed upon arrival, you must "
            "immediately file a Property Irregularity Report (PIR) at the airport baggage service desk "
            "before exiting customs. For damaged bags, a written claim must be submitted to the airline "
            "within 7 days. If the bag is not delivered within 21 days, it is declared officially lost, "
            "and the airline must reimburse the fair value of contents with purchase receipts."
        ),
        "lexical_q": "What is the filing deadline for damaged luggage under MONTREAL-CONV-BAGGAGE-1288?",
        "semantic_q": "What should I do right away at the airport if my suitcase doesn't show up on the carousel?",
        "hybrid_q": "Montreal Convention lost luggage reimbursement 1288 SDR and PIR claim deadline",
    },
    {
        "id_prefix": "DOC-LAW-OVERBOOKING",
        "domain": "passenger_rights",
        "code": "EU261-OVERBOOK-BUMP",
        "title": "Involuntary Denied Boarding and Overbooking Rights",
        "text": (
            "Aviation Consumer Protection Standard EU261-OVERBOOK-BUMP: When an airline overbooks a flight "
            "and cannot accommodate all confirmed passengers, it must first call for volunteers willing to "
            "surrender their seats in exchange for agreed benefits. If insufficient volunteers come forward "
            "and you are bumped against your will, you are entitled to immediate cash compensation (€250 "
            "to €600 based on distance), a choice between a full ticket refund or an alternate flight at "
            "the earliest opportunity, and free care including food, refreshments, phone calls, and hotel "
            "accommodation if re-routed the next day."
        ),
        "lexical_q": "What immediate assistance is required when bumped under EU261-OVERBOOK-BUMP?",
        "semantic_q": "What are my rights if the airline sold too many tickets and won't let me board?",
        "hybrid_q": "Overbooking involuntary denied boarding compensation rights and hotel accommodation",
    },

    # --- PASSPORTS, VISAS & ENTRY RULES ---
    {
        "id_prefix": "DOC-VISA-JAPAN",
        "domain": "passports_visas",
        "code": "JAPAN-VISA-FREE-90DAYS",
        "title": "Japan Entry Requirements for Tourism and 90-Day Visa Exemption",
        "text": (
            "Ministry of Foreign Affairs Policy JAPAN-VISA-FREE-90DAYS: Citizens of 68 countries, "
            "including the European Union, United States, Canada, United Kingdom, and Australia, do not "
            "require a visa for short-term tourism visits to Japan up to 90 consecutive days. Travelers "
            "must hold a passport valid for the entire duration of their stay, show proof of a return or "
            "onward flight ticket, and have sufficient funds. Travelers are strongly encouraged to register "
            "online via Visit Japan Web prior to departure to generate QR codes for accelerated immigration "
            "and customs processing at Narita, Haneda, and Kansai airports."
        ),
        "lexical_q": "What is the maximum duration for visa exemption under policy JAPAN-VISA-FREE-90DAYS?",
        "semantic_q": "Do French or American tourists need to apply for a visa to spend two weeks on vacation in Japan?",
        "hybrid_q": "Japan 90 days visa free tourist entry requirements and Visit Japan Web",
    },
    {
        "id_prefix": "DOC-VISA-USA-ESTA",
        "domain": "passports_visas",
        "code": "USA-ESTA-VWP-72HRS",
        "title": "United States Electronic System for Travel Authorization (ESTA) Guidelines",
        "text": (
            "U.S. Customs and Border Protection Regulation USA-ESTA-VWP-72HRS: Under the Visa Waiver "
            "Program (VWP), citizens of participating countries traveling to the United States for "
            "tourism or business for 90 days or fewer must obtain an approved ESTA prior to boarding. "
            "Applications must be filed online at least 72 hours before flight departure. The official "
            "fee is $21 USD. An approved ESTA is valid for 2 years or until your passport expires, "
            "whichever comes first. Travelers who have visited Cuba, Iran, Iraq, Syria, or Sudan since "
            "March 2011 are ineligible for ESTA and must apply for a B1/B2 visa at a U.S. embassy."
        ),
        "lexical_q": "How many hours in advance must an ESTA be submitted under USA-ESTA-VWP-72HRS?",
        "semantic_q": "How do I get permission to visit New York on vacation without a traditional visa?",
        "hybrid_q": "US ESTA application 72 hours deadline 21 dollars fee and 90 days limit",
    },
    {
        "id_prefix": "DOC-VISA-PASSPORT-6MO",
        "domain": "passports_visas",
        "code": "PASSPORT-VALIDITY-6MONTH-RULE",
        "title": "The International Six-Month Passport Validity Requirement",
        "text": (
            "Border Control Standard PASSPORT-VALIDITY-6MONTH-RULE: Many popular international travel "
            "destinations—including Thailand, Indonesia (Bali), Egypt, Vietnam, Turkey, and Singapore—strictly "
            "enforce the six-month passport validity rule. This requires your passport to remain valid for at "
            "least six months beyond the planned date of departure from that country. Airlines will deny "
            "boarding at check-in if your passport has only 3 or 4 months left before expiration, even if "
            "your trip only lasts one week. In contrast, travel within the European Schengen zone for EU "
            "citizens requires only that the ID card or passport is valid during the trip."
        ),
        "lexical_q": "Which countries enforce passport rule PASSPORT-VALIDITY-6MONTH-RULE?",
        "semantic_q": "Can I travel abroad if my passport expires in three months?",
        "hybrid_q": "Six month passport validity rule for Thailand and Bali denied boarding",
    },
    {
        "id_prefix": "DOC-VISA-SCHENGEN-90",
        "domain": "passports_visas",
        "code": "SCHENGEN-90-180-CALCULATOR",
        "title": "The Schengen 90/180-Day Rule for Non-EU Visitors",
        "text": (
            "European Union Border Code SCHENGEN-90-180-CALCULATOR: Non-EU/EEA nationals who do not require "
            "a visa (such as Americans, British citizens post-Brexit, Canadians, and Australians) can "
            "stay inside the Schengen Area for a maximum of 90 days within any rolling 180-day period. "
            "The calculation is dynamic: on every day of stay, the traveler must look back at the past 180 "
            "days and ensure the total cumulative count does not exceed 90 days. Overstaying this limit "
            "can result in substantial fines, deportation, and a multi-year ban from entering all 29 "
            "Schengen member states."
        ),
        "lexical_q": "What penalty is imposed for overstaying under SCHENGEN-90-180-CALCULATOR?",
        "semantic_q": "How long can a British or American citizen stay in France and Italy as a tourist?",
        "hybrid_q": "Schengen 90 days in 180 days rolling window rule and overstay penalties",
    },

    # --- CITY & DESTINATION GUIDES ---
    {
        "id_prefix": "DOC-CITY-PARIS",
        "domain": "city_destinations",
        "code": "PARIS-METRO-NAVIGO-PASS",
        "title": "Paris Public Transportation and Tourist Navigo Card Guide",
        "text": (
            "Paris Tourism Protocol PARIS-METRO-NAVIGO-PASS: The Paris Metro and RER system is operated by "
            "RATP. The old cardboard paper tickets (Ticket t+) have been phased out in favor of the reloadable "
            "Navigo Easy card (card cost €2.00) or contactless phone validation. For travelers staying from "
            "Monday through Sunday, the Navigo Semaine pass offers unlimited travel across Zones 1 to 5 "
            "(including Charles de Gaulle Airport and Versailles) for approximately €31.60. To travel from "
            "CDG Airport to central Paris, take RER B (single ticket €11.80, travel time 35-45 minutes). "
            "Be aware that single Metro t+ tickets are not valid for suburban RER stations outside Zone 1."
        ),
        "lexical_q": "How much does the Navigo Semaine pass cost under PARIS-METRO-NAVIGO-PASS?",
        "semantic_q": "What is the best and cheapest way to take the train from Paris Charles de Gaulle airport to downtown?",
        "hybrid_q": "Paris metro Navigo Easy card cost and RER B airport transit",
    },
    {
        "id_prefix": "DOC-CITY-TOKYO",
        "domain": "city_destinations",
        "code": "TOKYO-TRANSIT-SUICA-PASMO",
        "title": "Tokyo Transport: Welcome Suica, Pasmo IC Cards, and Shinkansen Luggage Rules",
        "text": (
            "Japan National Tourism Guide TOKYO-TRANSIT-SUICA-PASMO: Getting around Tokyo is fastest using "
            "rechargeable IC cards like Suica or Pasmo, which work across all JR train lines, private Tokyo "
            "Metro subway lines, and city buses. Due to global semiconductor shortages, tourists should "
            "obtain the Welcome Suica or Pasmo Passport card at airport kiosks, or add a digital Suica card "
            "directly to Apple Wallet on iPhone. On the Tokaido Shinkansen bullet train between Tokyo, Kyoto, "
            "and Osaka, luggage whose total dimensions (length + width + height) exceed 160 cm up to 250 cm "
            "requires an advance seat reservation with dedicated oversized baggage area, otherwise a ¥1,000 "
            "penalty applies."
        ),
        "lexical_q": "What dimension threshold requires oversized baggage reservation under TOKYO-TRANSIT-SUICA-PASMO?",
        "semantic_q": "How do you pay for the subway in Tokyo and do you need cash for the train?",
        "hybrid_q": "Tokyo Suica Apple wallet card and Shinkansen bullet train oversized luggage rules",
    },
    {
        "id_prefix": "DOC-CITY-ROME",
        "domain": "city_destinations",
        "code": "ROME-COLOSSEUM-ZTL-RESTRICT",
        "title": "Rome Travel Advice: Colosseum Booking, City Tax, and ZTL Driving Restrictions",
        "text": (
            "Rome Municipality Tourism Guide ROME-COLOSSEUM-ZTL-RESTRICT: Tickets for the Colosseum, Roman "
            "Forum, and Palatine Hill must be booked weeks in advance online with a nominated time slot. "
            "Visitors staying in hotels, B&Bs, or vacation rentals in Rome are subject to a municipal tourist "
            "city tax (Contributo di Soggiorno) ranging from €4.00 to €10.00 per person per night depending on "
            "accommodation star rating, payable in cash upon check-in. If renting a car, never drive into the "
            "historical center marked ZTL (Zona a Traffico Limitato); automatic cameras photograph license plates "
            "and trigger fines starting at €110 per unauthorized crossing."
        ),
        "lexical_q": "What fine applies for entering a restricted traffic zone under ROME-COLOSSEUM-ZTL-RESTRICT?",
        "semantic_q": "Can I drive a rental car around the historical streets of central Rome?",
        "hybrid_q": "Rome tourist city tax per night and Colosseum advance reservation ZTL rules",
    },
    {
        "id_prefix": "DOC-CITY-NEWYORK",
        "domain": "city_destinations",
        "code": "NYC-SUBWAY-OMNY-TIPPING",
        "title": "New York City Guide: Subway OMNY Tap-to-Pay and Tipping Etiquette",
        "text": (
            "New York City Visitor Guide NYC-SUBWAY-OMNY-TIPPING: Riding the MTA New York City Subway costs "
            "$2.90 per ride. You do not need to buy a physical MetroCard; simply tap any contactless credit card "
            "or smartphone with Apple Pay / Google Pay at the turnstiles using OMNY. After 12 paid rides in a "
            "calendar week using the exact same payment method, all subsequent rides for the remainder of that "
            "week are automatically free (fare capping at $34.00). In sit-down restaurants, tipping is standard "
            "practice and expected: 18% to 22% of the pre-tax bill for good service, as server wages rely on tips."
        ),
        "lexical_q": "What is the subway fare capping threshold under NYC-SUBWAY-OMNY-TIPPING?",
        "semantic_q": "How does paying for the New York subway with your phone work, and how much should you tip?",
        "hybrid_q": "New York subway OMNY contactless fare 2.90 and 18-20 percent restaurant tipping",
    },
    {
        "id_prefix": "DOC-CITY-MARRAKECH",
        "domain": "city_destinations",
        "code": "MARRAKECH-MEDINA-DIRHAM-TIPS",
        "title": "Marrakech Travel Guide: Medina Navigation, Currency, and Haggling",
        "text": (
            "Morocco Tourism Practical Guide MARRAKECH-MEDINA-DIRHAM-TIPS: The official currency is the Moroccan "
            "Dirham (MAD). While high-end hotels accept cards, daily transactions in the souks and food stalls "
            "require cash. ATMs are plentiful near Jemaa el-Fnaa square. When shopping in the souks for leather, "
            "carpets, or spices, polite bartering is part of the cultural interaction; a typical opening counter-offer "
            "starts around 40% to 50% below the quoted price. For taxis from Marrakech Menara Airport to the "
            "city center, official flat rates are posted at the airport taxi stand (approx. 70 to 100 MAD by day); "
            "always confirm the fare before entering or insist on the meter (compteur)."
        ),
        "lexical_q": "What is the standard airport taxi fare into city center under MARRAKECH-MEDINA-DIRHAM-TIPS?",
        "semantic_q": "Is bargaining expected when buying souvenirs in the markets of Marrakech?",
        "hybrid_q": "Marrakech souks haggling etiquette Moroccan Dirham cash and airport taxi fare",
    },

    # --- TRAVEL PRACTICALITIES & TECH ---
    {
        "id_prefix": "DOC-TECH-ESIM",
        "domain": "practical_hacks",
        "code": "ESIM-ROAMING-SETUP-GUIDE",
        "title": "International Data Roaming and Digital eSIM Installation Guide",
        "text": (
            "Mobile Travel Technology Manual ESIM-ROAMING-SETUP-GUIDE: To avoid exorbitant international roaming "
            "bills from your domestic mobile carrier, travelers with modern smartphones (iPhone XS and newer, "
            "Google Pixel 3+, Samsung Galaxy S20+) can install a digital travel eSIM from providers like Airalo, "
            "Holafly, or Maya Mobile. Purchase and install the eSIM profile via QR code before departing. Upon "
            "arrival at your foreign destination, switch your phone's 'Mobile Data' setting to the travel eSIM while "
            "keeping your primary SIM active for SMS verification codes. Ensure 'Data Roaming' is toggled ON for "
            "the eSIM, but toggled strictly OFF for your primary domestic carrier."
        ),
        "lexical_q": "How should data roaming toggles be set according to ESIM-ROAMING-SETUP-GUIDE?",
        "semantic_q": "How can I get internet on my smartphone in another country without paying huge roaming fees?",
        "hybrid_q": "eSIM installation guide Airalo Holafly and data roaming configuration",
    },
    {
        "id_prefix": "DOC-TECH-DUTYFREE",
        "domain": "practical_hacks",
        "code": "DUTY-FREE-LIMITS-EU-CUSTOMS",
        "title": "Customs Duty-Free Allowances for Alcohol, Tobacco, and Gifts Entering the EU",
        "text": (
            "Customs and Tax Administration Manual DUTY-FREE-LIMITS-EU-CUSTOMS: Travelers arriving in the European "
            "Union from a non-EU country (including the UK and USA) by air are subject to strict duty-free limits. "
            "Each traveler aged 17 or over may bring: either 200 cigarettes, OR 100 cigarillos, OR 50 cigars, OR "
            "250g of tobacco. For alcohol: 1 liter of spirits over 22% ABV (whiskey, vodka, rum), OR 2 liters of "
            "fortified wine or sparkling wine under 22% ABV, plus 4 liters of still wine and 16 liters of beer. "
            "Other goods and gifts are exempt from customs duty up to a maximum value of €430 per air passenger."
        ),
        "lexical_q": "What is the maximum monetary value for gift duty exemption under DUTY-FREE-LIMITS-EU-CUSTOMS?",
        "semantic_q": "How many bottles of alcohol and packs of cigarettes can you bring back home from a flight?",
        "hybrid_q": "EU duty free allowances 200 cigarettes 1 liter spirits and 430 euro gift limit",
    },
    {
        "id_prefix": "DOC-TECH-JETLAG",
        "domain": "practical_hacks",
        "code": "JETLAG-PREVENT-CIRCADIAN-6H",
        "title": "Circadian Rhythm Adaptation and Long-Haul Jet Lag Prevention",
        "text": (
            "Aviation Health Protocol JETLAG-PREVENT-CIRCADIAN-6H: Traveling across more than 3 time zones "
            "disrupts your body's circadian clock. When flying eastward (e.g., New York to Paris), adjust your "
            "sleep schedule 1 hour earlier each night for 3 days before travel. Onboard the aircraft, immediately "
            "set your watch to the destination time zone, drink at least 250 ml of water per hour of flight, "
            "and avoid alcohol and caffeine, which exacerbate dehydration in cabin air (humidity < 15%). Upon "
            "arrival, seek bright outdoor sunlight in the morning to suppress melatonin production, and stay "
            "awake until at least 9:00 PM local time to anchor your sleep cycle."
        ),
        "lexical_q": "How much water intake is recommended per flight hour under JETLAG-PREVENT-CIRCADIAN-6H?",
        "semantic_q": "How can you beat jet lag quickly when flying across different time zones?",
        "hybrid_q": "Jet lag prevention sunlight exposure dehydration 250ml water per hour",
    },
]


def generate_full_travel_corpus() -> tuple[list[dict], list[dict]]:
    """Generate 100+ rich documents and matching queries."""
    corpus: list[dict] = []
    queries: list[dict] = []

    # 1. Expand the core specs into 4 realistic variations each (exact facts, operational guides, traveler tips, FAQ)
    for spec in TRAVEL_SPECS:
        prefix = spec["id_prefix"]
        domain = spec["domain"]
        code = spec["code"]
        title = spec["title"]
        base_text = spec["text"]

        # Variant 1: Official Regulation & Exact Fact
        v1_id = f"{prefix}-REG-V1"
        corpus.append({
            "doc_id": v1_id,
            "title": f"Official Regulation: {title} (Reference {code})",
            "text": f"Regulatory Code: {code}. {base_text}",
            "domain": domain,
            "metadata": {"type": "regulation", "code": code},
        })

        # Variant 2: Traveler Practical FAQ
        v2_id = f"{prefix}-FAQ-V2"
        corpus.append({
            "doc_id": v2_id,
            "title": f"Frequently Asked Questions: {title}",
            "text": (
                f"Frequently asked questions regarding {title}. When dealing with code {code}, "
                f"travelers frequently inquire about limits and exemptions. {base_text} Remember to "
                "always check airline or consular alerts 24 hours prior to travel for temporary amendments."
            ),
            "domain": domain,
            "metadata": {"type": "faq", "code": code},
        })

        # Variant 3: Airport Ground Staff Operational Handbook
        v3_id = f"{prefix}-OPS-V3"
        corpus.append({
            "doc_id": v3_id,
            "title": f"Airport Station Operations & Gate Handling: {title}",
            "text": (
                f"Ground agent operational instructions for {code}. When passengers present boarding passes, "
                f"verify compliance with the following protocol: {base_text} Discrepancies must be logged "
                "at the gate counter before gate closure."
            ),
            "domain": domain,
            "metadata": {"type": "operations", "code": code},
        })

        # Variant 4: Traveler Community Review & Real-World Tips
        v4_id = f"{prefix}-TIPS-V4"
        corpus.append({
            "doc_id": v4_id,
            "title": f"Community Traveler Field Guide: {title}",
            "text": (
                f"Traveler feedback and real-world experience concerning {code}. In practical scenarios: "
                f"{base_text} Packing strategically and taking photos of bag dimensions beforehand can save "
                "time and eliminate stress during security checkpoint inspections."
            ),
            "domain": domain,
            "metadata": {"type": "community_tips", "code": code},
        })

        # Matching Benchmark Queries
        queries.append({
            "query_id": f"Q-LEX-{code}",
            "category": "exact_lexical",
            "query_text": spec["lexical_q"],
            "relevant_doc_ids": [v1_id, v2_id, v3_id, v4_id],
        })
        queries.append({
            "query_id": f"Q-SEM-{code}",
            "category": "semantic_paraphrase",
            "query_text": spec["semantic_q"],
            "relevant_doc_ids": [v1_id, v2_id, v4_id],
        })
        queries.append({
            "query_id": f"Q-HYB-{code}",
            "category": "mixed_hybrid",
            "query_text": spec["hybrid_q"],
            "relevant_doc_ids": [v1_id, v3_id],
        })

    # 2. Add 40 realistic general travel advisories (distractors & broader knowledge)
    cities = [
        ("Barcelona", "Spain", "T-Casual card for 10 trips on metro and bus, Sagrada Familia tickets, tapas in El Born, pickpocket vigilance in Gothic Quarter."),
        ("Kyoto", "Japan", "Fushimi Inari shrine 24h open, Arashiyama bamboo grove early morning, Gion geisha district respect etiquette, bus day pass."),
        ("Venice", "Italy", "New €5 day-tripper access fee on peak weekends, Vaporetto water bus pass, luggage transport on cobblestone bridges, high tide sirens."),
        ("London", "United Kingdom", "Contactless bank card on Tube, Elizabeth line to Heathrow, free world-class museums, West End theatre day tickets via TKTS booth."),
        ("Sydney", "Australia", "Opal transit card with weekend daily caps, Bondi to Coogee coastal walk, Manly Ferry scenic harbor cruise, sun protection factor 50+ UV."),
        ("Singapore", "Singapore", "Changi Airport Jewel indoor waterfall, strictly no chewing gum in public, MRT subway cleanliness laws, Hawker center dining."),
        ("Istanbul", "Turkey", "Istanbulkart rechargeable card for ferries and trams, Hagia Sophia visitor guidelines, Grand Bazaar bargaining, Turkish tea hospitality."),
        ("Amsterdam", "Netherlands", "OV-chipkaart on trams and trains, bicycle path right-of-way awareness, Anne Frank House book 6 weeks ahead, canal cruise tours."),
        ("Berlin", "Germany", "BVG transit validate paper tickets before boarding, Sunday flea market at Mauerpark, Museum Island pass, cash preferred in bars."),
        ("Reykjavik", "Iceland", "Flybus transfer from Keflavik Airport, Blue Lagoon pre-booking mandatory, Northern Lights forecast aurora index, credit cards accepted everywhere.")
    ]

    for _idx, (city, country, advice) in enumerate(cities, start=1):
        for var in range(1, 5):
            doc_id = f"DOC-DEST-{city.upper()}-V{var}"
            corpus.append({
                "doc_id": doc_id,
                "title": f"Traveler Advisory: Visiting {city}, {country} (Edition {var})",
                "text": (
                    f"Official Travel Bulletin for {city}, {country}. Important practical information: "
                    f"{advice} Always carry digital copies of travel insurance documents and store emergency "
                    f"embassy contacts securely on your phone."
                ),
                "domain": "city_destinations",
                "metadata": {"city": city, "country": country, "edition": var},
            })

    return corpus, queries


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    corpus, queries = generate_full_travel_corpus()

    corpus_path = data_dir / "corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for doc in corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    queries_path = data_dir / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"Generated {len(corpus)} Travel & Airlines documents in {corpus_path}")
    print(f"Generated {len(queries)} benchmark queries in {queries_path}")


if __name__ == "__main__":
    main()
