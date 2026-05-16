import os

print('Social Media Sentiment Analysis Project')
print('--------------------------------------')

print('1. Train Model')
print('2. Run Dashboard')

choice = input('Enter choice: ')

if choice == '1':
    os.system('python src/train_model.py')

elif choice == '2':
    os.system('streamlit run app/streamlit_app.py')

else:
    print('Invalid choice')