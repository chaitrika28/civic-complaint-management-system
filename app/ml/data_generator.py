"""
Generates a realistic synthetic training set so the whole pipeline (department
classifier + priority model + RAG index) can be trained and demoed without
needing a pre-existing municipal dataset. Replace this with a loader for real
historical complaint data (e.g. read_csv from `data/real_complaints.csv`) once
that's available -- the rest of the pipeline is agnostic to the data source.
"""
import random
import pandas as pd

random.seed(42)

TEMPLATES = {
    "Water Supply & Sewage": {
        "Critical": [
            "Sewage overflow flooding the entire street near {loc}, contaminated water entering homes, urgent action needed",
            "Major water pipe burst near {loc} flooding the road, no water supply to the whole area for 2 days",
            "Open manhole with sewage overflow right outside {loc}, extremely hazardous, someone could fall in",
        ],
        "High": [
            "No water supply in {loc} for the last 3 days, residents are struggling badly",
            "Sewage leak near {loc} causing bad smell and health hazard for nearby households",
            "Contaminated water coming from the tap in {loc}, worried about disease outbreak",
        ],
        "Medium": [
            "Water pressure has been very low in {loc} for over a week now",
            "Minor leakage from the water pipeline near {loc}, needs repair soon",
            "Irregular water supply timing in {loc}, causing inconvenience to residents",
        ],
        "Low": [
            "Requesting a new water meter connection to be installed at {loc}",
            "Water bill seems incorrect for {loc}, please review and correct",
            "Would like information about water supply schedule for {loc}",
        ],
    },
    "Electricity": {
        "Critical": [
            "Live exposed wire sparking near {loc}, extremely dangerous, children play in that area",
            "Complete power blackout in {loc} due to transformer explosion, urgent repair needed",
            "Electric pole leaning dangerously and sparking near {loc}, risk of electrocution",
        ],
        "High": [
            "Frequent power cuts in {loc} for the past week disrupting daily life",
            "Transformer near {loc} making loud noise and overheating, seems unsafe",
            "Streetlights not working in {loc} for 10 days, area is completely dark at night",
        ],
        "Medium": [
            "Voltage fluctuation damaging appliances in {loc}, needs technician visit",
            "One streetlight not working near {loc}, please repair",
            "Electric meter reading seems faulty at {loc}",
        ],
        "Low": [
            "Requesting new electricity connection for a property in {loc}",
            "Need duplicate electricity bill copy for {loc}",
            "Asking about the process to shift the meter location in {loc}",
        ],
    },
    "Roads & Infrastructure": {
        "Critical": [
            "Road collapsed near {loc} creating a huge crater, multiple accidents already happened",
            "Bridge near {loc} showing major cracks, looks like it could collapse anytime",
            "Massive pothole caused a serious accident near {loc}, immediate repair required",
        ],
        "High": [
            "Deep potholes all over the main road in {loc}, causing frequent two-wheeler accidents",
            "Road near {loc} washed away after rains, vehicles unable to pass",
            "Broken road divider near {loc} is a traffic hazard, needs urgent fixing",
        ],
        "Medium": [
            "Uneven road surface in {loc} causing discomfort to commuters",
            "Footpath near {loc} is broken and needs repair",
            "Road markings have faded near {loc}, needs repainting",
        ],
        "Low": [
            "Requesting a speed bump be installed near {loc} school zone",
            "Asking for status update on the road widening project in {loc}",
            "Suggest adding more streetlights along the new road near {loc}",
        ],
    },
    "Sanitation & Waste Management": {
        "Critical": [
            "Huge garbage pile near {loc} rotting for weeks, disease outbreak risk, unbearable smell",
            "Medical waste dumped illegally near {loc}, serious health hazard for residents",
            "Overflowing garbage bins near {loc} hospital attracting stray animals and disease",
        ],
        "High": [
            "Garbage not collected in {loc} for over 10 days, piling up badly",
            "Dead animal lying uncollected near {loc} for days, terrible smell and hazard",
            "Illegal dumping ground formed near {loc}, needs urgent clearance",
        ],
        "Medium": [
            "Garbage truck comes irregularly in {loc}, missing pickups often",
            "Public dustbin near {loc} is broken and needs replacement",
            "Street sweeping hasn't happened in {loc} for a while",
        ],
        "Low": [
            "Requesting an additional dustbin be placed near {loc}",
            "Asking about the waste segregation guidelines for {loc} residents",
            "Suggest a public awareness drive on cleanliness in {loc}",
        ],
    },
    "Public Health": {
        "Critical": [
            "Suspected dengue outbreak near {loc}, several people hospitalized, urgent fumigation needed",
            "Contaminated food being sold near {loc} school, multiple children fell sick",
            "Stagnant water breeding mosquitoes near {loc}, outbreak risk is very high",
        ],
        "High": [
            "Stray dog bites reported near {loc}, residents scared to walk outside",
            "Unhygienic conditions at the public toilet near {loc}, needs urgent cleaning",
            "Mosquito breeding spot near {loc} not being treated despite repeated complaints",
        ],
        "Medium": [
            "Requesting a health camp be organized in {loc} for elderly residents",
            "Public health center near {loc} is understaffed, long waiting times",
            "Need pest control drive scheduled for {loc}",
        ],
        "Low": [
            "Asking for the vaccination schedule at the {loc} health center",
            "Requesting health awareness pamphlets be distributed in {loc}",
            "Question about registration process for {loc} community health program",
        ],
    },
    "Law & Order / Safety": {
        "Critical": [
            "Armed robbery reported near {loc} last night, residents extremely afraid, need patrol",
            "Violent altercation happening right now near {loc}, immediate police response needed",
            "Group of people trapped in a building fire near {loc}, urgent rescue needed",
        ],
        "High": [
            "Repeated chain snatching incidents near {loc}, women feel unsafe walking alone",
            "Unauthorized construction blocking emergency exit near {loc}, safety risk",
            "Frequent late-night disturbances and fights near {loc}, residents unable to sleep",
        ],
        "Medium": [
            "Requesting additional police patrol in {loc} during evening hours",
            "Suspicious loitering noticed near {loc} for the past few days",
            "Noise complaint regarding loud events near {loc} beyond permitted hours",
        ],
        "Low": [
            "Asking about the process to file a police verification request in {loc}",
            "Requesting a community policing meeting be organized in {loc}",
            "Question about noise ordinance timing rules for {loc}",
        ],
    },
    "Parks & Environment": {
        "Critical": [
            "Large tree fell across the road near {loc} blocking traffic, urgent removal needed",
            "Illegal deforestation happening rapidly near {loc}, urgent intervention required",
            "Toxic chemical smell spreading from a factory near {loc}, residents feeling unwell",
        ],
        "High": [
            "Park near {loc} has broken play equipment causing injuries to children",
            "Overgrown vegetation near {loc} blocking visibility at a busy junction",
            "Illegal tree cutting reported in the park near {loc}",
        ],
        "Medium": [
            "Park near {loc} needs better maintenance, grass overgrown",
            "Requesting more waste bins in the park near {loc}",
            "Broken benches in the park at {loc} need replacement",
        ],
        "Low": [
            "Suggesting new plants be added to the park near {loc}",
            "Requesting extended park opening hours at {loc}",
            "Asking about tree plantation drive registration in {loc}",
        ],
    },
    "Traffic Management": {
        "Critical": [
            "Traffic signal completely dead at the busy junction near {loc}, major accidents happening",
            "Massive traffic pileup near {loc} after signal failure, ambulance unable to pass",
            "Illegally parked truck near {loc} blocking emergency vehicle access completely",
        ],
        "High": [
            "Traffic signal malfunctioning near {loc} causing daily jams during peak hours",
            "No zebra crossing near {loc} school, children crossing dangerously",
            "Illegal parking near {loc} regularly blocking one full lane",
        ],
        "Medium": [
            "Requesting a traffic signal timer display be added near {loc}",
            "Pedestrian crossing signal too short near {loc}, elderly can't cross in time",
            "Suggesting a one-way system for the congested lane near {loc}",
        ],
        "Low": [
            "Asking about applying for a parking permit near {loc}",
            "Requesting additional traffic signage near {loc}",
            "Suggestion box: add bike lane markings near {loc}",
        ],
    },
}

LOCATIONS = [
    "Gandhi Road", "MG Nagar", "Lake View Colony", "Sector 12", "Anna Nagar",
    "Church Street", "Railway Colony", "Green Park", "Nehru Street", "Ward 7",
    "Riverside Layout", "Old Town Market", "Hill View Apartments", "Bus Stand Road",
    "Central School Zone", "City Hospital Junction", "Industrial Area Phase 2",
    "New Colony", "East Extension", "West Gate Circle",
]

RESOLUTION_NOTES = {
    "Water Supply & Sewage": "Dispatched maintenance crew, repaired the pipeline/leak, and restored supply within 24-48 hours.",
    "Electricity": "Sent electrical team to repair the fault, replaced damaged equipment, and restored power supply.",
    "Roads & Infrastructure": "Road repair crew filled potholes/repaired the surface; barricades installed until asphalt work completed.",
    "Sanitation & Waste Management": "Waste collection team dispatched, area cleared and sanitized, collection schedule corrected.",
    "Public Health": "Health department team conducted fumigation/inspection and issued preventive advisory to residents.",
    "Law & Order / Safety": "Local police station notified, patrol frequency increased in the area, case logged for follow-up.",
    "Parks & Environment": "Parks maintenance team dispatched to clear/repair the reported issue; inspection scheduled.",
    "Traffic Management": "Traffic department repaired/adjusted the signal and deployed personnel during peak hours as an interim fix.",
}


def generate_dataset(n_per_bucket: int = 12) -> pd.DataFrame:
    rows = []
    complaint_id = 1
    for dept, priority_map in TEMPLATES.items():
        for priority, templates in priority_map.items():
            for _ in range(n_per_bucket):
                template = random.choice(templates)
                loc = random.choice(LOCATIONS)
                text = template.format(loc=loc)
                # add light stylistic noise so exact duplicates don't dominate TF-IDF
                if random.random() < 0.3:
                    text += " Please look into this at the earliest."
                if random.random() < 0.2:
                    text += " This is not the first time we are facing this issue."

                is_resolved = random.random() < 0.6
                rows.append({
                    "id": complaint_id,
                    "text": text,
                    "location": loc,
                    "department": dept,
                    "priority": priority,
                    "status": "Resolved" if is_resolved else random.choice(["Open", "In Progress"]),
                    "resolution_notes": RESOLUTION_NOTES[dept] if is_resolved else None,
                })
                complaint_id += 1
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.shape)
    print(df["department"].value_counts())
    print(df["priority"].value_counts())
