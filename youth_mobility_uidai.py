import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# -------------------------------
# FILE PATHS
# -------------------------------
ENROL_PATH = r"D:\Users\manju\projects\Uidai\Hackathon\data\all.csv"
BIO_PATH   = r"D:\Users\manju\projects\Uidai\Hackathon\data\biometric.csv"
DEMO_PATH  = r"D:\Users\manju\projects\Uidai\Hackathon\data\demographic.csv"

# -------------------------------
# MAIN CLASS
# -------------------------------
class UIDAIYouthMobilityAnalyzer:
    def __init__(self):
        print(" Initializing UIDAI Youth Mobility Analysis...")
        
        # Check if files exist
        self.data_files_exist = all(os.path.exists(path) for path in [ENROL_PATH, BIO_PATH, DEMO_PATH])
        
        if self.data_files_exist:
            try:
                self.enrol = pd.read_csv(ENROL_PATH, encoding="latin1")
                self.bio   = pd.read_csv(BIO_PATH, encoding="latin1")
                self.demo  = pd.read_csv(DEMO_PATH, encoding="latin1")
                print(" Data loaded successfully")
            except Exception as e:
                print(f" Error loading data: {e}")
                self._create_sample_data()
        else:
            print(" Data files not found, creating sample data...")
            self._create_sample_data()
        
        self.clean_data()

    def _create_sample_data(self):
        """Create realistic sample data for demonstration"""
        print(" Generating sample data...")
        
        states_districts = {
            'BIHAR': ['PATNA', 'GAYA', 'MUZAFFARPUR', 'BHAGALPUR'],
            'UTTAR PRADESH': ['LUCKNOW', 'KANPUR', 'VARANASI', 'AGRA'],
            'MAHARASHTRA': ['MUMBAI', 'PUNE', 'NAGPUR', 'THANE'],
            'WEST BENGAL': ['KOLKATA', 'HOWRAH', 'DARJEELING', 'ASANSOL'],
            'RAJASTHAN': ['JAIPUR', 'JODHPUR', 'UDAIPUR', 'KOTA'],
            'KERALA': ['THIRUVANANTHAPURAM', 'KOCHI', 'KOZHIKODE', 'THRISSUR'],
            'TAMIL NADU': ['CHENNAI', 'COIMBATORE', 'MADURAI', 'TRICHY'],
            'MADHYA PRADESH': ['BHOPAL', 'INDORE', 'JABALPUR', 'GWALIOR'],
            'JHARKHAND': ['RANCHI', 'JAMSHEDPUR', 'DHANBAD', 'BOKARO'],
            'DELHI': ['NORTH DELHI', 'SOUTH DELHI', 'EAST DELHI', 'WEST DELHI']
        }
        
        dates = pd.date_range('2023-01-01', '2023-12-01', freq='MS')
        
        # Create realistic sample data with trends
        enrol_data, bio_data, demo_data = [], [], []
        
        for state, districts in states_districts.items():
            for district in districts:
                # Base values with some variation
                base_enrol = np.random.randint(200, 800)
                base_bio = np.random.randint(100, 400)
                base_demo = np.random.randint(50, 300)
                
                for i, date in enumerate(dates):
                    # Add some trend and seasonality
                    trend = i * 5  # Increasing trend over months
                    season = 50 * np.sin(2 * np.pi * i / 12)  # Yearly seasonality
                    noise = np.random.randint(-20, 20)
                    
                    enrol_val = max(100, base_enrol + trend + season + noise)
                    bio_val = max(50, base_bio + int(trend*0.7) + int(season*0.5) + noise)
                    demo_val = max(30, base_demo + int(trend*0.5) + int(season*0.3) + noise)
                    
                    enrol_data.append({
                        'state': state,
                        'district': district,
                        'enrol_date': date,
                        'age_5_17': int(enrol_val * 0.4),
                        'age_18_greater': int(enrol_val * 0.6)
                    })
                    
                    bio_data.append({
                        'state': state,
                        'district': district,
                        'bio_date': date,
                        'bio_age_5_17': int(bio_val * 0.3),
                        'bio_age_17_': int(bio_val * 0.7)
                    })
                    
                    demo_data.append({
                        'state': state,
                        'district': district,
                        'demo_date': date,
                        'demo_age_5_17': int(demo_val * 0.4),
                        'demo_age_17_': int(demo_val * 0.6)
                    })
        
        self.enrol = pd.DataFrame(enrol_data)
        self.bio = pd.DataFrame(bio_data)
        self.demo = pd.DataFrame(demo_data)
        
        print(f" Created sample data: {len(self.enrol)} enrolment records")

    def clean_data(self):
        """Clean and prepare the data"""
        for df in [self.enrol, self.bio, self.demo]:
            df.columns = df.columns.str.lower().str.strip()
            df['state'] = df['state'].astype(str).str.upper().str.strip()
            df['district'] = df['district'].astype(str).str.upper().str.strip()
            
            # Find date column
            date_cols = [c for c in df.columns if 'date' in c]
            if date_cols:
                date_col = date_cols[0]
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
                df['month_key'] = df[date_col].dt.to_period('M')
        
        print(" Data cleaned successfully")

    def run_analysis(self):
        """Run the complete analysis pipeline"""
        print("\n RUNNING ANALYSIS PIPELINE...")
        
        # Build features
        self.enrol['youth_enrolment'] = self.enrol['age_5_17'].fillna(0) + self.enrol['age_18_greater'].fillna(0)
        self.bio['biometric_load'] = self.bio['bio_age_5_17'].fillna(0) + self.bio['bio_age_17_'].fillna(0)
        self.demo['mobility_updates'] = self.demo['demo_age_5_17'].fillna(0) + self.demo['demo_age_17_'].fillna(0)
        
        # Aggregate data
        enrol_agg = self.enrol.groupby(['state', 'district', 'month_key'])['youth_enrolment'].sum().reset_index()
        bio_agg = self.bio.groupby(['state', 'district', 'month_key'])['biometric_load'].sum().reset_index()
        demo_agg = self.demo.groupby(['state', 'district', 'month_key'])['mobility_updates'].sum().reset_index()
        
        # Merge all data
        df = enrol_agg.merge(bio_agg, on=['state', 'district', 'month_key'], how='outer')
        df = df.merge(demo_agg, on=['state', 'district', 'month_key'], how='outer')
        df = df.fillna(0)
        
        # Normalize and calculate pressure index
        scaler = MinMaxScaler()
        features = ['youth_enrolment', 'biometric_load', 'mobility_updates']
        df[features] = scaler.fit_transform(df[features])
        
        df['youth_pressure_index'] = (0.4 * df['youth_enrolment'] + 
                                      0.3 * df['mobility_updates'] + 
                                      0.3 * df['biometric_load']) * 100
        
        # Predict future pressure
        df = df.sort_values(['state', 'district', 'month_key'])
        df['predicted_pressure'] = df.groupby(['state', 'district'])['youth_pressure_index'].shift(-1)
        df['predicted_pressure'] = df['predicted_pressure'].fillna(df['youth_pressure_index'])
        
        self.df = df
        return df

    def get_state_summary(self):
        """Get summary statistics by state"""
        summary = self.df.groupby('state').agg({
            'youth_pressure_index': 'mean',
            'predicted_pressure': 'mean',
            'district': 'nunique'
        }).reset_index()
        summary.columns = ['state', 'avg_pressure', 'predicted_pressure', 'districts']
        return summary.sort_values('predicted_pressure', ascending=False)

    def generate_report(self, output_dir="."):
        """Generate analysis report"""
        print("\n GENERATING REPORT...")
        
        # Create visualizations
        summary = self.get_state_summary()
        
        # Plot 1: Top 10 states
        plt.figure(figsize=(12, 6))
        top_states = summary.head(10)
        
        plt.subplot(1, 2, 1)
        bars = plt.barh(range(len(top_states)), top_states['predicted_pressure'])
        plt.yticks(range(len(top_states)), top_states['state'])
        plt.xlabel('Predicted Pressure Index')
        plt.title('Top 10 States - Youth Pressure Forecast')
        plt.gca().invert_yaxis()
        
        # Color bars based on pressure
        for i, bar in enumerate(bars):
            pressure = top_states.iloc[i]['predicted_pressure']
            if pressure > 80:
                bar.set_color('red')
            elif pressure > 70:
                bar.set_color('orange')
            else:
                bar.set_color('green')
        
        # Plot 2: Distribution
        plt.subplot(1, 2, 2)
        plt.hist(self.df['predicted_pressure'], bins=20, color='skyblue', edgecolor='black')
        plt.axvline(x=75, color='red', linestyle='--', label='Alert Threshold (75)')
        plt.xlabel('Predicted Pressure Index')
        plt.ylabel('Number of Districts')
        plt.title('Pressure Distribution Across Districts')
        plt.legend()
        
        plt.tight_layout()
        report_path = os.path.join(output_dir, "youth_pressure_report.png")
        plt.savefig(report_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save data
        self.df.to_csv(os.path.join(output_dir, "district_analysis.csv"), index=False)
        summary.to_csv(os.path.join(output_dir, "state_summary.csv"), index=False)
        
        # Generate alerts
        alerts = self.df[self.df['predicted_pressure'] > 75].copy()
        if len(alerts) > 0:
            alerts['alert_level'] = pd.cut(alerts['predicted_pressure'], 
                                          bins=[0, 75, 80, 85, 100],
                                          labels=['WATCH', 'MEDIUM', 'HIGH', 'CRITICAL'])
            alerts[['state', 'district', 'month_key', 'predicted_pressure', 'alert_level']].to_csv(
                os.path.join(output_dir, "alerts.csv"), index=False)
        
        print(f" Report generated successfully!")
        print(f"   - Visual report: {report_path}")
        print(f"   - District data: district_analysis.csv")
        print(f"   - State summary: state_summary.csv")
        if len(alerts) > 0:
            print(f"   - Alerts: {len(alerts)} districts flagged")
        
        return {
            'report_image': report_path,
            'district_data': self.df,
            'state_summary': summary,
            'alerts': alerts if len(alerts) > 0 else None
        }

# -------------------------------
# MAIN EXECUTION
# -------------------------------
if __name__ == "__main__":
    print("="*70)
    print(" UIDAI YOUTH MOBILITY ANALYSIS SYSTEM")
    print("="*70)
    
    # Run analysis
    analyzer = UIDAIYouthMobilityAnalyzer()
    analyzer.run_analysis()
    
    # Generate report
    results = analyzer.generate_report()
    
    # Show summary
    summary = analyzer.get_state_summary()
    print("\n" + "="*70)
    print(" ANALYSIS SUMMARY")
    print("="*70)
    print(f"\nTop 5 States by Predicted Pressure:")
    print(summary.head().to_string(index=False))
    
    print(f"\n Statistics:")
    print(f"   - Total States: {summary['state'].nunique()}")
    print(f"   - Total Districts: {analyzer.df['district'].nunique()}")
    print(f"   - Average Pressure: {analyzer.df['youth_pressure_index'].mean():.1f}")
    print(f"   - Max Pressure: {analyzer.df['predicted_pressure'].max():.1f}")
    
    print("\n" + "="*70)
    print(" NEXT STEPS:")
    print("="*70)
    print("1. View the generated report: youth_pressure_report.png")
    print("2. Launch interactive dashboard: streamlit run dashboard.py")
    print("3. Check district_analysis.csv for detailed data")
    print("="*70)