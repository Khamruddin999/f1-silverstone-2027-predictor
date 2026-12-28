import os
import requests
import pandas as pd

os.makedirs("data", exist_ok=True)

def fetch_season_results(year):
    url = f"https://api.jolpi.ca/ergast/f1/{year}/results.json?limit=1000"
    response = requests.get(url)
    response.raise_for_status()
    races = response.json()["MRData"]["RaceTable"]["Races"]
    
    rows = []
    for race in races:
        circuit_id = race["Circuit"]["circuitId"]
        race_name = race["raceName"]
        round_num = int(race["round"])
        
        for res in race["Results"]:
            rows.append({
                "season": int(race["season"]),
                "round": round_num,
                "circuit_id": circuit_id,
                "race_name": race_name,
                "driver_id": res["Driver"]["driverId"],
                "driver_name": f"{res['Driver']['givenName']} {res['Driver']['familyName']}",
                "driver_code": res["Driver"].get("code", res["Driver"]["driverId"][:3].upper()),
                "constructor_id": res["Constructor"]["constructorId"],
                "constructor_name": res["Constructor"]["name"],
                "grid": int(res["grid"]) if int(res["grid"]) > 0 else 20,
                "position": int(res["position"]),
                "points": float(res["points"]),
                "status": res["status"]
            })
    return rows

if __name__ == "__main__":
    all_rows = []
    # Fetch 2022 to 2026 seasons data
    for yr in range(2022, 2027):
        print(f"Fetching {yr} season...")
        try:
            all_rows.extend(fetch_season_results(yr))
        except Exception as e:
            print(f"Could not fetch {yr}: {e}")
            
    df = pd.DataFrame(all_rows)
    df.to_csv("data/f1_historical.csv", index=False)
    print(f"Saved {len(df)} rows to data/f1_historical.csv")
    #overall data is fetched
    