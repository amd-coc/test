import gradio as gr
import pickle
import numpy as np
import pandas as pd

# load
with open('studentRF.pkl', 'rb') as f:
    model = pickle.load(f)

def predict_gpa(gender,age, address, famsize, Pstatus, M_Edu, F_Edu, M_Job, F_Job, relationship, smoker, tuition_fee, time_friends, ssc_result):
    columns = [
        'gender', 'age' , 'address', 'famsize', 'Pstatus', 'M_Edu', 'F_Edu', 'M_Job', 'F_Job', 'relationship', 'smoker', 'tuition_fee', 'time_friends', 'ssc_result']

    inputDF = pd.DataFrame([[
        gender, age, address, famsize, Pstatus, M_Edu, F_Edu, M_Job, F_Job, relationship, smoker, tuition_fee, time_friends, ssc_result]],
        columns=columns)

    # The model may expect specific dtypes/encodings for categorical columns.
    # Make sure the DataFrame column names and order match what the model was trained on.
    prediction = model.predict(inputDF)[0]

    # return a plain Python float clipped to the expected GPA range
    return float(np.clip(prediction, 0, 5))

inputs = [


    gr.Radio(['M', "F"], label = "Gender"),
    gr.Number(label = 'Age', value = 18),
    gr.Radio(['Urban', 'Rural'], label = 'Address'),
    gr.Radio(['GT3', 'LE3'], label='Family Size'),
    gr.Radio(['Together', 'Apart'], label='Parent Status'),
    gr.Slider(0, 4, step = 1, label='Mother Edu'),
    gr.Slider(0, 4, step = 1, label='Father Edu'),
    gr.Dropdown(['At Home', 'Health', 'Other', 'services', 'Teacher'], label='Mother Job'),
    gr.Dropdown(['Teacher', 'Health', 'Other', 'services', 'Business', 'Farmer'], label='Father Job'),
    gr.Dropdown(['Yes', 'No'], label='Relationship'),
    gr.Dropdown(['Yes', 'No'], label='Smoker'),
    gr.Number(label='Tuition Fee', value = 10000),
    gr.Slider(1, 5, step = 1, label='Time with Friends'),
    gr.Number(label='SSC Result (GPA)', value=3.0)


]   
#

# interface
app = gr.Interface(
    fn = predict_gpa,
    inputs=inputs,
    outputs=gr.Number(label='Predicted HSC GPA'),
    title='HSC Result Predictor'
)

#launch
app.launch()