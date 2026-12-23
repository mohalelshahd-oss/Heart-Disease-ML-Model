// XGBoost inference using the notebook's preprocessing and exported trees.
function predictPages(raw, model) {
  const f = {};
  const yes = key => Number(raw[key] === 'Yes');
  for (const key of model.binary) f[key] = yes(key);
  f.AgeCategory = model.age.indexOf(raw.AgeCategory);
  f.GenHealth = model.health.indexOf(raw.GenHealth);
  f.Sex_Male = Number(raw.Sex === 'Male');
  f.Race_White = Number(raw.Race === 'White');
  for (const [key, [center, scale]] of Object.entries(model.numeric))
    f[key] = (Number(raw[key]) - center) / scale;
  f.BadDays_Total = Number(raw.PhysicalHealth) + Number(raw.MentalHealth);
  f.ChronicCount = yes('Stroke') + yes('KidneyDisease') + yes('Asthma') + yes('SkinCancer') + yes('Diabetic');
  f.RiskBehaviors = yes('Smoking') + yes('AlcoholDrinking') + Number(raw.PhysicalActivity === 'No');
  const bmi = Number(raw.BMI), sleep = Number(raw.SleepTime);
  f.BMI_Category = bmi < 18.5 ? 0 : bmi < 25 ? 1 : bmi < 30 ? 2 : 3;
  f.Sleep_Abnormal = Number(sleep < 6 || sleep > 9);
  f.Age_x_GenHealth = f.AgeCategory * (4 - f.GenHealth);
  f.Age_x_Diabetic = f.AgeCategory * yes('Diabetic');
  f.DiffWalk_x_Health = yes('DiffWalking') * (4 - f.GenHealth);
  for (const [key, [center, scale]] of Object.entries(model.engineered))
    f[key] = (f[key] - center) / scale;
  const x = model.selected.map(key => Math.fround(f[key]));
  let margin = model.base;
  for (let node of model.trees) {
    while (Array.isArray(node)) node = x[node[0]] < Math.fround(node[1]) ? node[2] : node[3];
    margin += node;
  }
  return 1 / (1 + Math.exp(-margin));
}
