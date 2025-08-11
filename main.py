import streamlit as st
import pickle
import pandas as pd
import xgboost as xgb


model = xgb.Booster()
model.load_model('FoodDeliveryTimesModel.json')
scaler = pickle.load(open('FoodDeliveryTimesscaler.pkl', 'rb'))

# try:
#     st.success("xgboost is successfully imported!")
# except ModuleNotFoundError:
#     st.error("xgboost is NOT installed!")


st.title("Minimum Delivery Time Prediction\n This belongs to Egypt\'s Restaurant\n Please Fill it to know the less time for Food Delivery")

Distance_km = st.number_input("The Distence in \'Kilo Meter \"km\" \' between Restaurant and Client :", step=1.0 , min_value = 0.0)

Weather  = st.selectbox("The Status of the Weather Now :- :",options=['Windy' , 'Clear' , 'Foggy' , 'Rainy' , 'Snowy'] )
Weather = int(0) if Weather== 'Windy' else int(1) if Weather== 'Clear' else int(2) if Weather== 'Foggy' else int(3) if Weather== 'Rainy' else int(4)

Traffic_Level = st.selectbox("Traffic level Type :-", options=['Low' ,'Medium' ,'High' ])
Traffic_Level = int(0) if Traffic_Level== 'Low' else int(1) if Traffic_Level== 'Medium' else int(2) 

Time_of_Day = st.selectbox("The Peroid Of Day Now :-", options=['Afternoon' ,'Evening' , 'Night' , 'Morning'])
Time_of_Day = int(0) if Time_of_Day== 'Afternoon' else int(1) if Time_of_Day== 'Evening' else int(2) if Time_of_Day== 'Night' else int(3) 

Vehicle_Type = st.selectbox("Which Vehicle used to deliver the food ",options=['Scooter' , 'Bike' , 'Car'])
Vehicle_Type = int(0) if Vehicle_Type== 'Scooter' else int(1) if Vehicle_Type== 'Bike' else int(2) 


Preparation_Time_min = st.number_input("Minimum Time in \'minutes\' used for prepare the food", step=1.0 , min_value=1.0)

Courier_Experience_yrs = st.number_input("Number of Years the client spend with restaurant :-", step=1.0 , min_value=1.0) 

if st.button("Predict The Minimum Delivery Time"):
    input_data = pd.DataFrame([{
        "Distance_km" :Distance_km ,
        "Weather" : Weather  ,
        "Traffic_Level" : Traffic_Level ,
        "Time_of_Day" : Time_of_Day ,
        "Vehicle_Type"  :  Vehicle_Type ,
        "Preparation_Time_min" : Preparation_Time_min ,
        "Courier_Experience_yrs" : Courier_Experience_yrs
    }])

    input_scaled = scaler.transform(input_data)
    input_scaled = xgb.DMatrix(input_scaled)  
    prediction = model.predict(input_scaled) 

    st.success(f" The Predicted Minimum  Food Delivery Time is ->  {prediction[0]:,.2f} minitue ")