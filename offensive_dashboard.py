# offensive_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr

st.set_page_config(layout="wide", page_title="NHL Offensive Analysis")

st.title("🏒 NHL Offensive DNA & Predictive Analysis")
st.markdown("---")

# --- Data Loading with Error Handling ---
@st.cache_data
def load_data():
    try:
        dna_profiles = pd.read_csv('offensive_dna_profiles.csv')
        archetypes = pd.read_csv('offensive_archetypes.csv')
        predictions = pd.read_csv('offensive_predictions.csv')
        feature_importance = pd.read_csv('offensive_feature_importance.csv')
        return dna_profiles, archetypes, predictions, feature_importance
    except FileNotFoundError as e:
        return None, None, None, None

dna_profiles, archetypes, predictions, feature_importance = load_data()

if dna_profiles is None:
    st.error("❌ Data files not found!")
    st.info("Please run the analysis first:\n```\npython offensive_analysis.py\n```")
    st.stop()

# Merge data
full_data = pd.merge(dna_profiles, archetypes[['Team', 'Archetype', 'Archetype Name']], on='Team')

# ===== TAB 1: OVERVIEW =====
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🎯 Archetypes", "📈 Success Analysis", "🔮 Predictions", "🔍 Team Details"])

with tab1:
    st.header("League Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Teams Analyzed", len(full_data))
    with col2:
        st.metric("Avg Pace Score", f"{full_data['avg_pace_score'].mean():.1f}")
    with col3:
        st.metric("Avg Shot Distance", f"{full_data['avg_shot_distance'].mean():.1f} ft")
    with col4:
        st.metric("Avg Shooting %", f"{full_data['team_shooting_pct'].mean():.1f}%")
    
    st.markdown("---")
    
    # Top/Bottom performers
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top 5: Shooting Percentage")
        top_shooters = full_data.nlargest(5, 'team_shooting_pct')[['Team', 'team_shooting_pct', 'total_shots']]
        st.dataframe(top_shooters.rename(columns={
            'team_shooting_pct': 'Shooting %',
            'total_shots': 'Total Shots'
        }).set_index('Team'), use_container_width=True)
    
    with col2:
        st.subheader("Top 5: High Pace Offense")
        top_pace = full_data.nlargest(5, 'avg_pace_score')[['Team', 'avg_pace_score', 'rebound_attempt_pct']]
        st.dataframe(top_pace.rename(columns={
            'avg_pace_score': 'Pace Score',
            'rebound_attempt_pct': 'Rebound %'
        }).set_index('Team'), use_container_width=True)

# ===== TAB 2: ARCHETYPES =====
with tab2:
    st.header("Offensive Archetypes")
    st.markdown("Teams grouped by similar offensive DNA characteristics. Values shown are **difference from league average** (positive = above average, negative = below average)")
    
    archetypes_list = sorted(full_data['Archetype Name'].unique())
    
    # Calculate league averages
    league_avg_pace = full_data['avg_pace_score'].mean()
    league_avg_distance = full_data['avg_shot_distance'].mean()
    league_avg_rebound = full_data['rebound_attempt_pct'].mean()
    league_avg_shooting = full_data['team_shooting_pct'].mean()
    
    for archetype_name in archetypes_list:
        teams_in_archetype = full_data[full_data['Archetype Name'] == archetype_name]
        
        # Calculate differences from league average
        diff_pace = teams_in_archetype['avg_pace_score'].mean() - league_avg_pace
        diff_distance = teams_in_archetype['avg_shot_distance'].mean() - league_avg_distance
        diff_rebound = teams_in_archetype['rebound_attempt_pct'].mean() - league_avg_rebound
        diff_shooting = teams_in_archetype['team_shooting_pct'].mean() - league_avg_shooting
        
        with st.expander(f"**{archetype_name}** ({len(teams_in_archetype)} teams)", expanded=False):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                # Higher pace is GOOD
                st.metric("Pace vs Avg", f"{diff_pace:+.2f}", delta=f"{abs(diff_pace):.2f} {'↑ Faster' if diff_pace > 0 else '↓ Slower'}", delta_color="inverse" if diff_pace < 0 else "normal")
            with col2:
                # Shorter distance is GOOD (closer to goal)
                st.metric("Distance vs Avg", f"{diff_distance:+.2f} ft", delta=f"{abs(diff_distance):.2f} {'↓ Closer' if diff_distance < 0 else '↑ Farther'}", delta_color="inverse" if diff_distance > 0 else "normal")
            with col3:
                # Higher rebound % is GOOD
                st.metric("Rebound % vs Avg", f"{diff_rebound:+.2f}%", delta=f"{abs(diff_rebound):.2f} {'↑ More' if diff_rebound > 0 else '↓ Less'}", delta_color="inverse" if diff_rebound < 0 else "normal")
            with col4:
                # Higher shooting % is GOOD
                st.metric("Shooting % vs Avg", f"{diff_shooting:+.2f}%", delta=f"{abs(diff_shooting):.2f} {'↑ Better' if diff_shooting > 0 else '↓ Worse'}", delta_color="inverse" if diff_shooting < 0 else "normal")
            
            st.write(f"**Teams:** {', '.join(teams_in_archetype['Team'].tolist())}")
            
            # Show detailed comparison table
            team_comparison = teams_in_archetype[['Team', 'avg_pace_score', 'avg_shot_distance', 'rebound_attempt_pct', 'team_shooting_pct']].copy()
            team_comparison['Pace Diff'] = team_comparison['avg_pace_score'] - league_avg_pace
            team_comparison['Distance Diff'] = team_comparison['avg_shot_distance'] - league_avg_distance
            team_comparison['Rebound Diff'] = team_comparison['rebound_attempt_pct'] - league_avg_rebound
            team_comparison['Shooting Diff'] = team_comparison['team_shooting_pct'] - league_avg_shooting
            
            display_table = team_comparison[['Team', 'Pace Diff', 'Distance Diff', 'Rebound Diff', 'Shooting Diff']].copy()
            display_table.columns = ['Team', 'Pace', 'Distance', 'Rebound %', 'Shooting %']
            
            st.dataframe(display_table.set_index('Team').style.format("{:+.2f}").apply(
                lambda s: s.apply(lambda v: 'color: green' if v > 0 else 'color: red' if v < 0 else 'color: black')
            ), use_container_width=True)

# ===== TAB 3: SUCCESS ANALYSIS =====
with tab3:
    st.header("Which DNA Leads to Success?")
    st.markdown("Correlation between offensive DNA metrics and league standing (lower rank = better)")
    
    if len(predictions) > 3:
        col1, col2, col3 = st.columns(3)
        
        # Calculate correlations
        metrics = ['avg_pace_score', 'avg_shot_distance', 'rebound_attempt_pct', 'team_shooting_pct']
        correlations = {}
        
        for metric in metrics:
            corr, p_value = pearsonr(predictions[metric], predictions['Standing Rank'])
            correlations[metric] = {'corr': corr, 'p_value': p_value}
        
        with col1:
            pace_corr = correlations['avg_pace_score']['corr']
            pace_p = correlations['avg_pace_score']['p_value']
            st.metric("Pace Score Correlation", f"{pace_corr:.3f}", delta="Significant" if pace_p < 0.05 else "Not sig.")
            st.caption(f"p-value: {pace_p:.3f}")
        
        with col2:
            dist_corr = correlations['avg_shot_distance']['corr']
            dist_p = correlations['avg_shot_distance']['p_value']
            st.metric("Shot Distance Correlation", f"{dist_corr:.3f}", delta="Significant" if dist_p < 0.05 else "Not sig.")
            st.caption(f"p-value: {dist_p:.3f}")
        
        with col3:
            shoot_corr = correlations['team_shooting_pct']['corr']
            shoot_p = correlations['team_shooting_pct']['p_value']
            st.metric("Shooting % Correlation", f"{shoot_corr:.3f}", delta="Significant" if shoot_p < 0.05 else "Not sig.")
            st.caption(f"p-value: {shoot_p:.3f}")
        
        st.markdown("---")
        
        # Scatter plots
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pace = px.scatter(predictions, x='avg_pace_score', y='Standing Rank',
                                 hover_data=['Team', 'team_shooting_pct'],
                                 title='Pace Score vs. Standing Rank',
                                 labels={'avg_pace_score': 'Average Pace Score', 'Standing Rank': 'Standing (Better ↑)'})
            fig_pace.update_yaxes(autorange="reversed")
            fig_pace.update_layout(height=400)
            st.plotly_chart(fig_pace, use_container_width=True)
        
        with col2:
            fig_shoot = px.scatter(predictions, x='team_shooting_pct', y='Standing Rank',
                                  hover_data=['Team', 'avg_pace_score'],
                                  title='Shooting % vs. Standing Rank',
                                  labels={'team_shooting_pct': 'Team Shooting %', 'Standing Rank': 'Standing (Better ↑)'})
            fig_shoot.update_yaxes(autorange="reversed")
            fig_shoot.update_layout(height=400)
            st.plotly_chart(fig_shoot, use_container_width=True)
        
        # Archetype success
        st.markdown("---")
        st.subheader("Average Standing by Archetype")
        archetype_success = predictions.groupby('Archetype Name')['Standing Rank'].mean().reset_index().sort_values('Standing Rank')
        
        fig_arch = px.bar(archetype_success, x='Archetype Name', y='Standing Rank',
                         title='Which Archetype Is Most Successful?',
                         labels={'Archetype Name': 'Offensive Archetype', 'Standing Rank': 'Avg Standing Rank'},
                         text='Standing Rank',
                         color='Standing Rank',
                         color_continuous_scale='RdYlGn_r')
        fig_arch.update_yaxes(autorange="reversed")
        fig_arch.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        st.plotly_chart(fig_arch, use_container_width=True)

# ===== TAB 4: PREDICTIONS =====
with tab4:
    st.header("🔮 Predictive Modeling")
    st.markdown("Machine learning model trained to predict standings based on offensive DNA")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Performance")
        st.info("""
        **Model Type:** Random Forest Regressor  
        **Features Used:** 5 offensive metrics  
        **Training Method:** 80/20 train-test split  
        **Metric:** R² Score (higher = better predictions)
        """)
        
        predictions_sorted = predictions.sort_values('Prediction Error')
        avg_error = predictions_sorted['Prediction Error'].mean()
        st.metric("Average Prediction Error", f"{avg_error:.2f} positions",
                 help="How many standings positions off on average")
    
    with col2:
        st.subheader("Feature Importance")
        st.markdown("What drives success? Ranked by importance:")
        
        fig_importance = px.bar(feature_importance, x='Importance', y='Feature',
                               orientation='h',
                               title='Which Offensive Metrics Matter Most?',
                               labels={'Importance': 'Importance Score', 'Feature': 'Metric'},
                               text='Importance')
        fig_importance.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        st.plotly_chart(fig_importance, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Prediction vs. Actual Standings")
    
    pred_vs_actual = predictions[['Team', 'Standing Rank', 'Predicted Standing', 'Prediction Error']].sort_values('Standing Rank')
    pred_vs_actual.columns = ['Team', 'Actual Rank', 'Predicted Rank', 'Error']
    
    fig_pred = px.scatter(pred_vs_actual, x='Actual Rank', y='Predicted Rank',
                         hover_data=['Team', 'Error'],
                         title='Predicted vs. Actual Standings',
                         labels={'Actual Rank': 'Actual Standing', 'Predicted Rank': 'Model Prediction'},
                         size='Error',
                         color='Error',
                         color_continuous_scale='Reds')
    
    # Add perfect prediction line
    fig_pred.add_trace(go.Scatter(x=[32, 1], y=[32, 1], mode='lines',
                                 name='Perfect Prediction',
                                 line=dict(color='green', dash='dash')))
    
    fig_pred.update_yaxes(autorange="reversed")
    fig_pred.update_xaxes(autorange="reversed")
    fig_pred.update_layout(height=500)
    st.plotly_chart(fig_pred, use_container_width=True)
    
    st.dataframe(pred_vs_actual.set_index('Team'), use_container_width=True)
    
    st.markdown("---")
    st.subheader("Top Predictions")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Best Predicted (Likely Higher Performers)**")
        best_pred = predictions.nsmallest(5, 'Predicted Standing')[['Team', 'Predicted Standing', 'Standing Rank', 'Prediction Error']]
        best_pred.columns = ['Team', 'Predicted', 'Actual', 'Error']
        st.dataframe(best_pred.set_index('Team'), use_container_width=True)
    
    with col2:
        st.write("**Most Unpredictable (Largest Errors)**")
        worst_pred = predictions.nlargest(5, 'Prediction Error')[['Team', 'Standing Rank', 'Predicted Standing', 'Prediction Error']]
        worst_pred.columns = ['Team', 'Actual', 'Predicted', 'Error']
        st.dataframe(worst_pred.set_index('Team'), use_container_width=True)

# ===== TAB 5: TEAM DETAILS =====
with tab5:
    st.header("Individual Team Analysis")
    
    selected_team = st.selectbox("Select a team:", sorted(full_data['Team'].unique()))
    
    team_data = full_data[full_data['Team'] == selected_team].iloc[0]
    team_pred = predictions[predictions['Team'] == selected_team]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Team", selected_team)
    with col2:
        st.metric("Archetype", team_data['Archetype Name'])
    with col3:
        if not team_pred.empty:
            st.metric("Actual Standing", int(team_pred['Standing Rank'].values[0]))
    with col4:
        if not team_pred.empty:
            st.metric("Predicted Standing", f"{team_pred['Predicted Standing'].values[0]:.0f}")
    
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Pace Score", f"{team_data['avg_pace_score']:.2f}",
                 help="Higher = faster offensive style")
    with col2:
        st.metric("Avg Shot Distance", f"{team_data['avg_shot_distance']:.2f} ft",
                 help="Average distance from goal")
    with col3:
        st.metric("Rebound Attempts", f"{team_data['rebound_attempt_pct']:.2f}%",
                 help="% of shots that are rebounds")
    with col4:
        st.metric("Shooting %", f"{team_data['team_shooting_pct']:.2f}%",
                 help="Goal conversion rate")
    
    # League comparison
    st.subheader("League Comparison")
    
    comparison_metrics = {
        'Pace Score': ('avg_pace_score', team_data['avg_pace_score']),
        'Shot Distance': ('avg_shot_distance', team_data['avg_shot_distance']),
        'Rebound %': ('rebound_attempt_pct', team_data['rebound_attempt_pct']),
        'Shooting %': ('team_shooting_pct', team_data['team_shooting_pct'])
    }
    
    for metric_name, (col_name, team_value) in comparison_metrics.items():
        league_avg = full_data[col_name].mean()
        league_std = full_data[col_name].std()
        z_score = (team_value - league_avg) / league_std if league_std > 0 else 0
        
        fig = go.Figure()
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=team_value,
            title={'text': metric_name},
            delta={'reference': league_avg},
            gauge={'axis': {'range': [full_data[col_name].min(), full_data[col_name].max()]},
                  'bar': {'color': "darkblue"},
                  'steps': [
                      {'range': [full_data[col_name].min(), league_avg], 'color': "lightgray"},
                      {'range': [league_avg, full_data[col_name].max()], 'color': "gray"}],
                  'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75,
                               'value': league_avg}}
        ))
        st.plotly_chart(fig, use_container_width=True)
    
    # Prediction details
    if not team_pred.empty:
        st.markdown("---")
        st.subheader("Prediction Details")
        
        actual = int(team_pred['Standing Rank'].values[0])
        predicted = int(team_pred['Predicted Standing'].values[0])
        error = int(team_pred['Prediction Error'].values[0])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Actual Position", actual)
        with col2:
            st.metric("Model Prediction", predicted)
        with col3:
            st.metric("Prediction Error", f"±{error}", delta="positions off")
        
        if error <= 2:
            st.success("✓ Model predicted this team's position very accurately!")
        elif error <= 5:
            st.info("ℹ️ Model prediction is within reasonable range")
        else:
            st.warning("⚠️ Performance differs from offensive DNA. Defensive or goaltending factors may be dominant.")
