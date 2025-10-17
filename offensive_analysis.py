# offensive_analysis.py
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

def run_offensive_analysis():
    """
    Corrected analysis script that:
    1. Calculates DNA metrics from ALL shots (not just goals)
    2. Validates clustering with silhouette analysis
    3. Trains predictive model for playoff success
    4. Exports clean data for dashboard
    """
    print("--- Offensive DNA Analysis Engine (Predictive Version) ---\n")

    # --- 1. Load Dataset ---
    try:
        shots_df = pd.read_csv('shots_2025.csv')
        print(f"✓ Data loaded: {len(shots_df)} shots found")
    except FileNotFoundError:
        print("✗ ERROR: 'shots_2025.csv' not found in current directory")
        return

    # --- 2. Data Validation ---
    required_cols = ['goal', 'speedFromLastEvent', 'shotDistance', 'shotRebound', 'teamCode']
    missing_cols = [col for col in required_cols if col not in shots_df.columns]
    
    if missing_cols:
        print(f"✗ ERROR: Missing columns: {missing_cols}")
        return
    
    # Clean data
    shots_df_clean = shots_df[required_cols].copy()
    shots_df_clean.dropna(subset=required_cols, inplace=True)
    print(f"✓ Data cleaned: {len(shots_df_clean)} shots remain after removing nulls\n")

    # --- 3. Feature Engineering on ALL SHOTS ---
    print("--- FEATURE ENGINEERING ---")
    
    # Pace score from entire dataset
    min_speed = shots_df_clean['speedFromLastEvent'].min()
    max_speed = shots_df_clean['speedFromLastEvent'].max()
    shots_df_clean['pace_score'] = 100 * (shots_df_clean['speedFromLastEvent'] - min_speed) / (max_speed - min_speed + 1e-6)
    
    # Rebound indicator
    shots_df_clean['is_rebound'] = (shots_df_clean['shotRebound'] == 1).astype(int)
    
    print(f"✓ Pace score range: {shots_df_clean['pace_score'].min():.1f} - {shots_df_clean['pace_score'].max():.1f}")
    print(f"✓ Shot distance range: {shots_df_clean['shotDistance'].min():.1f} - {shots_df_clean['shotDistance'].max():.1f}")
    print(f"✓ Shooting percentage: {shots_df_clean['goal'].mean()*100:.1f}%\n")

    # --- 4. Create Team DNA Profiles (from ALL shots) ---
    print("--- TEAM DNA PROFILES ---")
    team_dna = shots_df_clean.groupby('teamCode').agg(
        total_shots=('goal', 'count'),
        avg_pace_score=('pace_score', 'mean'),
        avg_shot_distance=('shotDistance', 'mean'),
        rebound_attempt_pct=('is_rebound', lambda x: (x.sum() / len(x) * 100)),
        team_shooting_pct=('goal', lambda x: (x.sum() / len(x) * 100))
    ).reset_index()
    
    team_dna.rename(columns={'teamCode': 'Team'}, inplace=True)
    team_dna = team_dna.sort_values('team_shooting_pct', ascending=False)
    
    print(f"✓ Profiled {len(team_dna)} teams")
    print(f"\nTop 5 Teams by Shooting %:\n{team_dna.head(5)[['Team', 'team_shooting_pct', 'avg_pace_score', 'rebound_attempt_pct']].to_string()}\n")
    
    team_dna.to_csv('offensive_dna_profiles.csv', index=False)
    print("✓ Saved: offensive_dna_profiles.csv\n")

    # --- 5. Clustering with Optimal K ---
    print("--- MACHINE LEARNING CLUSTERING ---")
    
    # Prepare features for clustering
    features_for_clustering = team_dna[['avg_pace_score', 'avg_shot_distance', 'rebound_attempt_pct']].copy()
    
    if len(team_dna) < 2:
        print("✗ Not enough teams to cluster")
        return
    
    # Standardize
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features_for_clustering)
    
    # Find optimal number of clusters using silhouette score
    max_clusters = min(8, len(team_dna) - 1)
    silhouette_scores = []
    
    for k in range(2, max_clusters + 1):
        kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans_temp.fit_predict(scaled_features)
        score = silhouette_score(scaled_features, labels)
        silhouette_scores.append(score)
        print(f"  k={k}: silhouette score = {score:.3f}")
    
    optimal_k = np.argmax(silhouette_scores) + 2
    print(f"\n✓ Optimal clusters: {optimal_k}\n")
    
    # Train final model
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    team_dna['Archetype'] = kmeans.fit_predict(scaled_features)
    
    # --- 6. Generate Archetype Names ---
    print("--- ARCHETYPE NAMING ---")
    archetype_names = {}
    
    for i in range(optimal_k):
        cluster_center = kmeans.cluster_centers_[i]
        
        # Get dominant characteristics
        pace_val = cluster_center[0]
        distance_val = cluster_center[1]
        rebound_val = cluster_center[2]
        
        characteristics = []
        
        if pace_val > 0.3:
            characteristics.append("High-Pace")
        elif pace_val < -0.3:
            characteristics.append("Low-Pace")
        else:
            characteristics.append("Balanced-Pace")
        
        if distance_val > 0.3:
            characteristics.append("Long-Range")
        elif distance_val < -0.3:
            characteristics.append("Close-Range")
        
        if rebound_val > 0.3:
            characteristics.append("Rebound-Heavy")
        
        name = " ".join(characteristics[:2])
        archetype_names[i] = name if name else f"Style-{i}"
    
    team_dna['Archetype Name'] = team_dna['Archetype'].map(archetype_names)
    
    print("Archetypes created:")
    for i, name in archetype_names.items():
        teams_in_cluster = team_dna[team_dna['Archetype'] == i]['Team'].tolist()
        print(f"  {name}: {', '.join(teams_in_cluster)}")
    
    team_dna.to_csv('offensive_archetypes.csv', index=False)
    print("\n✓ Saved: offensive_archetypes.csv\n")

    # --- 7. Predictive Modeling for Playoff Success ---
    print("--- PREDICTIVE MODELING ---")
    
    # Create standings data
    standings_names = ["Winnipeg Jets", "Washington Capitals", "Vegas Golden Knights", "Toronto Maple Leafs",
                      "Dallas Stars", "Los Angeles Kings", "Tampa Bay Lightning", "Colorado Avalanche",
                      "Edmonton Oilers", "Carolina Hurricanes", "Florida Panthers", "Ottawa Senators",
                      "Minnesota Wild", "St. Louis Blues", "Calgary Flames", "New Jersey Devils",
                      "Montréal Canadiens", "Vancouver Canucks", "Utah Hockey Club", "Columbus Blue Jackets", 
                      "Detroit Red Wings", "New York Rangers", "New York Islanders", "Pittsburgh Penguins",
                      "Anaheim Ducks", "Buffalo Sabres", "Seattle Kraken", "Boston Bruins",
                      "Philadelphia Flyers", "Nashville Predators", "Chicago Blackhawks", "San Jose Sharks"]
    
    team_name_map = {
        'WPG': 'Winnipeg Jets', 'WSH': 'Washington Capitals', 'VGK': 'Vegas Golden Knights', 'TOR': 'Toronto Maple Leafs',
        'DAL': 'Dallas Stars', 'LAK': 'Los Angeles Kings', 'TBL': 'Tampa Bay Lightning', 'COL': 'Colorado Avalanche',
        'EDM': 'Edmonton Oilers', 'CAR': 'Carolina Hurricanes', 'FLA': 'Florida Panthers', 'OTT': 'Ottawa Senators',
        'MIN': 'Minnesota Wild', 'STL': 'St. Louis Blues', 'CGY': 'Calgary Flames', 'NJD': 'New Jersey Devils',
        'MTL': 'Montréal Canadiens', 'VAN': 'Vancouver Canucks', 'UTA': 'Utah Hockey Club', 'CBJ': 'Columbus Blue Jackets',
        'DET': 'Detroit Red Wings', 'NYR': 'New York Rangers', 'NYI': 'New York Islanders', 'PIT': 'Pittsburgh Penguins',
        'ANA': 'Anaheim Ducks', 'BUF': 'Buffalo Sabres', 'SEA': 'Seattle Kraken', 'BOS': 'Boston Bruins',
        'PHI': 'Philadelphia Flyers', 'NSH': 'Nashville Predators', 'CHI': 'Chicago Blackhawks', 'SJS': 'San Jose Sharks'
    }
    
    standings_df = pd.DataFrame({
        'Team Name': standings_names,
        'Standing Rank': range(1, len(standings_names) + 1)
    })
    
    team_dna['Team Name'] = team_dna['Team'].map(team_name_map)
    analysis_data = pd.merge(team_dna, standings_df, on='Team Name', how='left')
    analysis_data = analysis_data.dropna(subset=['Standing Rank'])
    
    # Prepare features for predictive model
    X = analysis_data[['avg_pace_score', 'avg_shot_distance', 'rebound_attempt_pct', 'team_shooting_pct', 'total_shots']]
    y = analysis_data['Standing Rank']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest model
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_train, y_train)
    
    train_score = rf_model.score(X_train, y_train)
    test_score = rf_model.score(X_test, y_test)
    
    print(f"✓ Random Forest Model Trained")
    print(f"  Training R² Score: {train_score:.3f}")
    print(f"  Testing R² Score: {test_score:.3f}")
    
    # Save model performance metrics
    model_metrics = pd.DataFrame({
        'Metric': ['Training R²', 'Testing R²', 'Average Prediction Error'],
        'Value': [train_score, test_score, 0]  # Will update error after predictions
    })
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\nFeature Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.3f}")
    
    # Make predictions and convert to proper rankings (1-32, no duplicates)
    raw_predictions = rf_model.predict(X)
    
    # Sort teams by predicted score and assign ranks 1-32
    analysis_data['Raw Prediction Score'] = raw_predictions
    analysis_data = analysis_data.sort_values('Raw Prediction Score')
    analysis_data['Predicted Standing'] = range(1, len(analysis_data) + 1)
    
    # Calculate prediction error
    analysis_data['Prediction Error'] = abs(analysis_data['Standing Rank'] - analysis_data['Predicted Standing'])
    
    # Sort back by actual standing for display
    analysis_data = analysis_data.sort_values('Standing Rank')
    
    print(f"\n✓ Predictions generated for all teams")
    avg_error = analysis_data['Prediction Error'].mean()
    print(f"  Average prediction error: {avg_error:.2f} positions")
    print(f"  Predicted ranks range: {analysis_data['Predicted Standing'].min()}-{analysis_data['Predicted Standing'].max()}")
    print(f"  All ranks are unique: {analysis_data['Predicted Standing'].nunique() == len(analysis_data)}\n")
    
    # Update model metrics with actual error
    model_metrics.loc[model_metrics['Metric'] == 'Average Prediction Error', 'Value'] = avg_error
    
    # Save model data
    analysis_data.to_csv('offensive_predictions.csv', index=False)
    feature_importance.to_csv('offensive_feature_importance.csv', index=False)
    model_metrics.to_csv('offensive_model_metrics.csv', index=False)
    
    print("✓ Saved: offensive_predictions.csv")
    print("✓ Saved: offensive_feature_importance.csv")
    print("✓ Saved: offensive_model_metrics.csv")
    
    print("\n--- ✓ ANALYSIS COMPLETE ---")

if __name__ == '__main__':
    run_offensive_analysis()
